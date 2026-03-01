# Análise Detalhada e Profunda do Projeto RAVDESS - Reconhecimento de Emoções Faciais

## Índice
1. [Visão Geral do Projeto](#visão-geral)
2. [Estrutura do Repositório](#estrutura)
3. [Pipeline Completo de Dados](#pipeline-dados)
4. [Extração e Pré-processamento](#extração)
5. [Processamento e Normalização](#processamento)
6. [Arquitetura do Modelo](#arquitetura)
7. [Treinamento](#treinamento)
8. [Avaliação e Métricas](#avaliação)
9. [Tecnologias e Dependências](#tecnologias)

---

## 1. Visão Geral do Projeto {#visão-geral}

Este projeto implementa um sistema completo de **reconhecimento de emoções faciais** utilizando arquiteturas Transformer baseadas em self-attention. O sistema processa sequências temporais de landmarks faciais extraídos do dataset RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song) e classifica expressões faciais em 7 categorias emocionais distintas.

### Objetivo Principal
Desenvolver e treinar modelos de deep learning capazes de reconhecer emoções faciais a partir de dados de pose facial (landmarks), utilizando uma abordagem baseada em Transformers que processa sequências temporais curtas (100 frames) para aplicações em tempo real.

### Dataset Base
- **RAVDESS**: Dataset multimodal contendo vídeos de atores expressando diferentes emoções
- **2452 amostras** processadas de landmarks faciais
- **24 atores** diferentes (12 masculinos, 12 femininos)
- **7 classes de emoções**: neutral, happy, sad, angry, fearful, disgust, surprised

---

## 2. Estrutura do Repositório {#estrutura}

```
ravdessanalise/
├── FacialTracking_Actors_01-24/     # Dados brutos CSV (2452 arquivos)
├── data_traits/                      # Dados adicionais e metadados
├── rav_emot_database/                 # Dataset processado 2D
│   └── openface/1/
│       ├── X_train.npy               # Features de treino
│       ├── X_test.npy                # Features de teste
│       ├── y_train.npy               # Labels de treino
│       └── y_test.npy                # Labels de teste
├── rav_emot_3D/                      # Dataset processado 3D
│   └── openface/1/
│       └── [mesma estrutura]
├── EmoT/                             # Módulo principal do modelo
│   ├── bin/                          # Modelos treinados (.h5)
│   ├── logs/                         # Logs de treinamento
│   ├── results/                      # Resultados e métricas
│   ├── mpose/                        # Processamento de pose
│   ├── utils/                        # Utilitários e configurações
│   ├── main.py                       # Script principal
│   └── rav_emot_training.py          # Script de treinamento específico
├── ravdess_explore.ipynb             # Notebook de exploração e processamento
├── first_impressions.ipynb           # Análises exploratórias
└── README.md                         # Documentação básica
```

---

## 3. Pipeline Completo de Dados {#pipeline-dados}

O pipeline completo pode ser dividido em 5 etapas principais:

```
1. Extração de Landmarks (OpenFace) → 2. Carregamento e Parsing → 
3. Normalização Temporal → 4. Enriquecimento de Features → 
5. Preparação para Treinamento
```

---

## 4. Extração e Pré-processamento {#extração}

### 4.1 Dados Brutos

Os dados brutos consistem em **2452 arquivos CSV** localizados em `FacialTracking_Actors_01-24/`. Cada arquivo CSV contém:

- **68 landmarks faciais 2D** (coordenadas x, y) ou **70 pontos 3D** (68 landmarks + 2 pontos de gaze)
- **Múltiplos frames** por vídeo (varia entre amostras)
- **Metadados** codificados no nome do arquivo:
  - Identificador do ator (01-24)
  - Tipo de emoção (01-08)
  - Intensidade da emoção
  - Outras características

### 4.2 Estrutura dos Arquivos CSV

Cada CSV contém colunas organizadas da seguinte forma:

**Para dados 2D:**
- `x_0` a `x_67`: coordenadas X dos 68 landmarks
- `y_0` a `y_67`: coordenadas Y dos 68 landmarks
- Outras features do OpenFace (gaze, AU, etc.)

**Para dados 3D:**
- `X_0` a `X_67`: coordenadas X dos 68 landmarks
- `Y_0` a `Y_67`: coordenadas Y dos 68 landmarks  
- `Z_0` a `Z_67`: coordenadas Z dos 68 landmarks
- `gaze_0_x`, `gaze_0_y`, `gaze_0_z`: direção do olhar esquerdo
- `gaze_1_x`, `gaze_1_y`, `gaze_1_z`: direção do olhar direito

### 4.3 Função de Reconstrução (`ravdess_explore.ipynb`)

```python
def reconstruct_crop(df_sample):
    """Reconstrói landmarks 2D a partir do DataFrame"""
    rows = len(df_sample.index) 
    face_c = df_sample.loc[:,'x_0':'y_67'].values.reshape(rows, 68, 2)
    return np.hstack([face_c]).astype(int)

def reconstruct_crop_3D(df_sample):
    """Reconstrói landmarks 3D incluindo gaze"""
    rows = len(df_sample.index) 
    face_c = df_sample.loc[:,'X_0':'Z_67'].values.reshape(rows, 68, 3)
    eye_c = df_sample.loc[:,'gaze_0_x':'gaze_1_z'].values.reshape(rows, 2, 3)
    return np.hstack([face_c, eye_c])  # Total: 70 pontos
```

### 4.4 Parsing de Labels

O mapeamento de emoções é feito através da função `get_rav_item()`:

```python
label_map = {
    '01': 0,  # Neutral
    '02': 0,  # Neutral (calm)
    '03': 1,  # Happy
    '04': 2,  # Sad
    '05': 3,  # Angry
    '06': 4,  # Fearful
    '07': 5,  # Disgust
    '08': 6   # Surprised
}
```

O nome do arquivo é parseado para extrair:
- **Ator**: identificador numérico (1-24)
- **Emoção**: código de 2 dígitos mapeado para classe (0-6)
- **Outras características**: intensidade, repetição, etc.

### 4.5 Processamento Paralelo

O carregamento é otimizado usando processamento paralelo:

```python
with concurrent.futures.ProcessPoolExecutor(max_workers=64) as executor:
    all_paths = glob(f'{landmark_path}/*.csv')
    futures = {executor.submit(get_rav_item, path) for path in all_paths}
    for future in concurrent.futures.as_completed(futures):
        data = future.result()
        rav_samples.append(data)
```

**Resultado**: 2452 objetos `RAVitem` contendo:
- `points`: array numpy com shape `(frames, landmarks, coordenadas)`
- `label`: classe de emoção (0-6)
- `actor`: identificador do ator (1-24)

---

## 5. Processamento e Normalização {#processamento}

### 5.1 Normalização Temporal

**Problema**: Os vídeos têm durações diferentes, resultando em números variáveis de frames por amostra.

**Solução**: Algoritmo de equalização de tamanho (`len_equalizer`) que normaliza todas as sequências para **100 frames**.

#### Algoritmo de Equalização:

```python
def len_equalizer(rav_sample: RAVitem, size=100) -> np.array:
    """
    Normaliza sequências temporais para tamanho fixo usando interpolação inteligente.
    
    Estratégia:
    - Se f_num < size: Insere frames duplicados em posições estratégicas
    - Se f_num > size: Remove frames usando sampling uniforme
    """
    f_num, _, _ = rav_sample.points.shape
    new_p = rav_sample.points.copy()
    
    # Calcula jump list para distribuição uniforme
    s_diff = abs(size - f_num)
    jump = 1 + (f_num // (s_diff + 1))
    jump_list = list(range(0, f_num, jump))
    
    # Para sequências menores: inserção de frames
    if f_num < size:
        for j, i in enumerate(jump_list):
            ph_points = new_p[i]
            new_p = np.insert(new_p, i+j, ph_points, axis=0)
        
        # Preenche frames restantes aleatoriamente
        if len(new_p) < size:
            for i in random.sample(range(0, len(new_p)), size - len(new_p)):
                ph_points = new_p[i-1]
                new_p = np.insert(new_p, i, ph_points, axis=0)
    
    # Para sequências maiores: remoção de frames
    elif f_num > size:
        new_p = np.delete(new_p, jump_list, axis=0)
        if len(new_p) > size:
            new_p = np.delete(new_p, 
                             random.sample(range(0, len(new_p)), 
                                         len(new_p) - size), 
                             axis=0)
    
    return new_p
```

**Resultado**: Todas as sequências têm exatamente **100 frames**.

### 5.2 Divisão Train/Test

A divisão é feita **por ator** para garantir generalização:

```python
# Treino: atores 3-24 (22 atores)
train_X = df_rav.loc[df_rav['actor'].isin(list(range(3,25)))]

# Teste: atores 1-2 (2 atores)  
test_X = df_rav.loc[df_rav['actor'].isin(list(range(1,3)))]
```

**Motivação**: Evita vazamento de dados garantindo que atores do conjunto de teste nunca apareçam no treino.

### 5.3 Formato Final dos Dados

**Shape dos arrays numpy salvos:**
- `X_train.npy`: `(amostras_treino, 100, 68, 2)` para 2D
- `X_train.npy`: `(amostras_treino, 100, 70, 3)` para 3D
- `y_train.npy`: `(amostras_treino,)` com valores 0-6

---

## 6. Arquitetura do Modelo {#arquitetura}

### 6.1 Visão Geral: Emotion Transformer (EmoT)

O modelo é baseado na arquitetura **Action Transformer (AcT)**, adaptada para reconhecimento de emoções. Utiliza mecanismos de **self-attention** para capturar padrões temporais em sequências de landmarks faciais.

### 6.2 Componentes Principais

#### 6.2.1 Input Layer

```python
inputs = Input(shape=(100, 68*8))  # 100 frames × 68 landmarks × 8 canais
```

**Canais (8 total)**:
- 2 canais base (x, y) para landmarks 2D
- 2 canais de velocidade (vx, vy)
- 2 canais de aceleração (ax, ay)
- 2 canais de jerk (jx, jy)

#### 6.2.2 Feature Embedding

```python
x = Dense(d_model)(inputs)  # Projeção para dimensão do modelo
x = PatchClassEmbedding(d_model, n_frames=100)(x)
```

**PatchClassEmbedding** adiciona:
- **Class token**: token especial `[CLS]` para classificação
- **Positional encoding**: embeddings posicionais aprendidos ou fixos

#### 6.2.3 Transformer Encoder

```python
transformer = TransformerEncoder(
    d_model=d_model,           # Dimensão do embedding
    num_heads=n_heads,          # Número de cabeças de atenção
    d_ff=d_ff,                 # Dimensão da rede feed-forward
    dropout=dropout,           # Taxa de dropout
    activation=tf.nn.gelu,     # Função de ativação
    n_layers=n_layers          # Número de camadas
)
```

**Camadas do Encoder**:
1. **Multi-Head Self-Attention**
   - Calcula atenção entre todos os frames
   - Permite que o modelo aprenda dependências temporais longas
   - Múltiplas cabeças capturam diferentes tipos de relações

2. **Feed-Forward Network**
   - Rede MLP com GELU activation
   - Expande e contrai a dimensão (d_model → d_ff → d_model)

3. **Residual Connections & Layer Normalization**
   - Conecta entrada e saída de cada subcamada
   - Normalização para estabilidade do treinamento

#### 6.2.4 Classification Head

```python
x = Lambda(lambda x: x[:,0,:])(x)  # Extrai class token
x = Dense(mlp_head_size)(x)         # MLP intermediário
outputs = Dense(7)(x)                # 7 classes de emoção
```

### 6.3 Configurações de Modelo

O projeto suporta múltiplos tamanhos de modelo:

| Modelo | Heads | Layers | Embed Dim | MLP Size | Parâmetros |
|--------|-------|--------|-----------|----------|------------|
| micro  | 1     | 4      | 64        | 256      | ~100K      |
| small  | 2     | 5      | 128       | 256      | ~500K      |
| base   | 3     | 6      | 192       | 256      | ~1.5M      |
| large  | 4     | 6      | 256       | 512      | ~3M        |
| enormous| 8    | 10     | 256       | 512      | ~10M       |

### 6.4 Cálculo de Velocidades e Acelerações

O módulo `MPOSE` calcula features temporais derivadas:

```python
def add_velocities(self):
    """
    Calcula velocidades, acelerações e jerk para cada landmark.
    
    Velocidade: v[t] = p[t] - p[t-1]
    Aceleração: a[t] = p[t+1] - 2*p[t] + p[t-1]
    Jerk: j[t] = p[t+2] - 2*p[t+1] + 2*p[t-1] - p[t-2]
    """
    # Velocidade
    vel = (v2 - v1)[:-1, ...]  # Diferença entre frames consecutivos
    
    # Aceleração (segunda derivada)
    acc = (v3 - 2*v1 + v2)[2:, ...]
    
    # Jerk (terceira derivada)
    jrk = (v5 - 2*v4 + 2*v2 + v1)[4:, ...]
    
    # Concatena: [posições, acelerações, velocidades, jerk]
    data = np.concatenate((seq, acc, vel, jrk), axis=-1)
```

**Benefícios**:
- Captura dinâmica temporal além de posições estáticas
- Melhora a capacidade do modelo de distinguir emoções baseadas em movimento
- Features derivadas são invariantes a translações globais

---

## 7. Treinamento {#treinamento}

### 7.1 Pipeline de Treinamento

O treinamento é gerenciado pela classe `Trainer` em `utils/trainer.py`:

```python
class Trainer:
    def __init__(self, config, logger):
        self.config = config
        self.logger = logger
        # Inicializa configurações do modelo
        
    def get_data(self):
        # Carrega e prepara dados
        X_train, y_train, X_test, y_test = load_mpose(...)
        
    def get_model(self):
        # Constrói e compila modelo
        transformer = TransformerEncoder(...)
        self.model = self.build_act(transformer)
        
    def do_training(self):
        # Executa treinamento completo
        history = self.model.fit(...)
        return accuracy, balanced_accuracy, history
```

### 7.2 Preparação de Dados

#### 7.2.1 Carregamento via MPOSE

```python
dataset = MPOSE(
    pose_extractor='openface',
    split=1,
    preprocess=None,          # Sem pré-processamento adicional
    velocities=True,          # Inclui velocidades/acelerações
    remove_zip=False,
    verbose=False
)
X_train, y_train, X_test, y_test = dataset.get_data()
```

#### 7.2.2 Data Augmentation

O pipeline aplica aumentos de dados em tempo real:

```python
# 1. One-hot encoding
ds_train = ds_train.map(lambda x,y: one_hot(x, y, n_classes=7))

# 2. Random flip horizontal (probabilidade configurável)
ds_train = ds_train.map(random_flip)

# 3. Random noise (ruído gaussiano)
ds_train = ds_train.map(random_noise)

# 4. Shuffle e batch
ds_train = ds_train.shuffle(buffer_size)
ds_train = ds_train.batch(batch_size=256)
```

**Funções de Augmentation**:

```python
def random_flip(x, y):
    """Espelha landmarks horizontalmente com probabilidade 0.5"""
    choice = tf.random.uniform(shape=[], minval=0., maxval=1.)
    if choice >= 0.5:
        x = tf.math.multiply(x, [-1.0, 1.0])  # Inverte X, mantém Y
    return x, y

def random_noise(x, y):
    """Adiciona ruído gaussiano"""
    noise = tf.random.normal(shape, mean=0.0, stddev=0.05)
    x = x + noise
    return x, y
```

### 7.3 Otimização

#### 7.3.1 Learning Rate Schedule

Utiliza um schedule customizado baseado no Transformer original:

```python
class CustomSchedule(tf.keras.optimizers.schedules.LearningRateSchedule):
    def __call__(self, step):
        arg1 = tf.math.rsqrt(step)
        arg2 = step * (warmup_steps ** -1.5)
        return tf.math.rsqrt(d_model) * tf.math.minimum(arg1, arg2)
```

**Características**:
- **Warmup**: LR aumenta gradualmente nas primeiras iterações
- **Decay**: LR diminui proporcionalmente a `1/sqrt(step)`
- **Warmup steps**: 10% do total de steps

#### 7.3.2 Optimizer

```python
optimizer = tfa.optimizers.AdamW(
    learning_rate=schedule,
    weight_decay=0.00003,      # Regularização L2
    clipvalue=0.5,              # Gradient clipping
    clipnorm=1.0
)
```

**AdamW** (Adam with Weight Decay):
- Separa weight decay do momentum
- Mais estável que Adam tradicional
- Gradient clipping previne exploding gradients

### 7.4 Loss Function

```python
loss = tf.keras.losses.CategoricalCrossentropy(
    from_logits=True,
    label_smoothing=0.1
)
```

**Label Smoothing**:
- Suaviza labels one-hot (0.9 para classe correta, 0.1/6 para outras)
- Previne overfitting e overconfidence
- Melhora generalização

### 7.5 Callbacks

```python
checkpointer = tf.keras.callbacks.ModelCheckpoint(
    filepath=bin_path + model_name,
    monitor="val_accuracy",
    save_best_only=True,
    save_weights_only=True
)
```

**Estratégia**: Salva apenas os pesos do melhor modelo baseado em validação.

### 7.6 Hiperparâmetros de Treinamento

**Configuração padrão** (`ravdess_config.yaml`):

```yaml
N_EPOCHS: 3000              # Número máximo de épocas
BATCH_SIZE: 256             # Tamanho do batch
WEIGHT_DECAY: 0.0001        # Decay de pesos
WARMUP_PERC: 0.3           # Porcentagem de warmup
VAL_SIZE: 0.1              # 10% para validação
```

**Observação**: O treinamento pode parar antes de 3000 épocas devido ao early stopping implícito do ModelCheckpoint.

### 7.7 Validação Cruzada

O projeto suporta **k-fold cross-validation**:

```python
def do_benchmark(self):
    for split in range(1, SPLITS + 1):
        for fold in range(FOLDS):  # Default: 10 folds
            # Treina modelo com seed específico
            acc, bal_acc = self.do_training()
            acc_list.append(acc)
            bal_acc_list.append(bal_acc)
    
    # Calcula estatísticas agregadas
    mean_acc = np.mean(acc_list)
    std_acc = np.std(acc_list)
```

**Seeds fixos** garantem reprodutibilidade:
```python
SEEDS: [11331, 11435, 12123, 53453, 42344, 24234, 65747, 84443, 29345, 99543]
```

---

## 8. Avaliação e Métricas {#avaliação}

### 8.1 Métricas Principais

#### 8.1.1 Accuracy (Acurácia)

```python
accuracy_test = model.evaluate(X_test, y_test)[1]
```

**Definição**: Proporção de predições corretas sobre o total.

**Limitação**: Pode ser enganosa em datasets desbalanceados.

#### 8.1.2 Balanced Accuracy

```python
y_pred = np.argmax(model.predict(X_test), axis=1)
balanced_accuracy = sklearn.metrics.balanced_accuracy_score(y_true, y_pred)
```

**Definição**: Média das acurácias por classe.

**Fórmula**: `(TPR_class1 + TPR_class2 + ... + TPR_class7) / 7`

**Vantagem**: Mais robusta a desbalanceamento de classes.

### 8.2 Processo de Avaliação

```python
def do_training(self):
    # Treina modelo
    history = self.model.fit(...)
    
    # Carrega melhor modelo
    self.model.load_weights(best_checkpoint)
    
    # Avalia em teste
    _, accuracy_test = self.model.evaluate(ds_test)
    
    # Calcula balanced accuracy manualmente
    y_pred = np.argmax(model.predict(X_test), axis=1)
    balanced_accuracy = balanced_accuracy_score(y_true, y_pred)
    
    return accuracy_test, balanced_accuracy, history
```

### 8.3 Visualização de Resultados

O script `rav_emot_training.py` gera gráficos:

```python
plt.figure(figsize=(20, 5), dpi=400)

# Gráfico de acurácia
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title(f'Model Accuracy | Test: {accuracy_test:.4f}')
plt.ylabel('Accuracy')
plt.xlabel('Epoch')
plt.legend(['train', 'val'])

# Gráfico de loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('Model Loss')
plt.ylabel('Loss')
plt.xlabel('Epoch')
plt.legend(['train', 'val'])
```

### 8.4 Random Search de Hiperparâmetros

O projeto inclui busca automática de hiperparâmetros usando **Optuna**:

```python
def do_random_search(self):
    study = optuna.create_study(
        study_name='EmoT_random_search',
        direction="maximize",
        pruner=optuna.pruners.HyperbandPruner()
    )
    
    study.optimize(
        lambda trial: self.objective(trial),
        n_trials=256  # Número de tentativas
    )
```

**Hiperparâmetros otimizados**:
- `RN_STD`: Desvio padrão do ruído (0.0 - 0.05)
- `WEIGHT_DECAY`: Decay de pesos (1e-5 - 1e-3)
- `N_EPOCHS`: Número de épocas (200 - 400)
- `WARMUP_PERC`: Porcentagem de warmup (0.2 - 0.4)

**Pruning**: HyperbandPruner interrompe trials promissores cedo para eficiência.

---

## 9. Tecnologias e Dependências {#tecnologias}

### 9.1 Stack Tecnológico Principal

| Tecnologia | Versão | Uso |
|------------|--------|-----|
| Python | 3.7+ | Linguagem principal |
| TensorFlow | 2.6.0 | Framework de deep learning |
| NumPy | 1.19.5 | Computação numérica |
| Pandas | 1.1.5 | Manipulação de dados |
| scikit-learn | 1.0.2 | Métricas e validação |
| Optuna | 2.8.0 | Otimização de hiperparâmetros |
| TensorFlow Addons | 0.14.0 | Extensões do TF |
| PyYAML | 6.0 | Configurações |
| Matplotlib | 3.3.4 | Visualização |

### 9.2 Bibliotecas Especializadas

- **OpenFace**: Extração de landmarks faciais (pré-processamento externo)
- **MPOSE**: Biblioteca customizada para processamento de pose
- **TensorFlow Datasets**: Integração com datasets

### 9.3 Requisitos de Hardware

- **GPU**: Recomendado (CUDA-compatible)
- **RAM**: Mínimo 8GB (recomendado 16GB+)
- **Armazenamento**: ~5GB para dados processados

---

## 10. Fluxo Completo de Execução

### 10.1 Pipeline End-to-End

```
1. EXTRAÇÃO (ravdess_explore.ipynb)
   ├── Carrega CSVs brutos
   ├── Reconstrói landmarks
   ├── Parseia labels
   └── Salva objetos RAVitem

2. NORMALIZAÇÃO (ravdess_explore.ipynb)
   ├── Equaliza tamanhos temporais
   ├── Divide train/test
   └── Salva arrays numpy

3. TREINAMENTO (rav_emot_training.py)
   ├── Carrega dados via MPOSE
   ├── Adiciona velocidades/acelerações
   ├── Aplica augmentations
   ├── Treina modelo Transformer
   └── Avalia e salva resultados

4. AVALIAÇÃO
   ├── Calcula accuracy
   ├── Calcula balanced accuracy
   └── Gera visualizações
```

### 10.2 Comandos de Execução

**Treinamento simples**:
```bash
python EmoT/rav_emot_training.py
```

**Benchmark completo**:
```bash
python EmoT/main.py --benchmark
```

**Random search**:
```bash
python EmoT/main.py --search
```

---

## 11. Pontos Fortes do Projeto

1. **Pipeline Completo**: Desde dados brutos até modelo treinado
2. **Arquitetura Moderna**: Uso de Transformers para sequências temporais
3. **Features Ricas**: Inclui velocidades e acelerações além de posições
4. **Robustez**: Validação cruzada e balanced accuracy
5. **Reprodutibilidade**: Seeds fixos e versionamento de modelos
6. **Escalabilidade**: Suporta múltiplos tamanhos de modelo
7. **Otimização**: Busca automática de hiperparâmetros

---

## 12. Limitações e Considerações

1. **Dependência de OpenFace**: Requer pré-processamento externo
2. **Tamanho Fixo**: Sequências normalizadas para 100 frames podem perder informação
3. **Divisão por Ator**: Teste limitado a 2 atores pode não ser representativo
4. **Dataset Específico**: Treinado apenas em RAVDESS (atores profissionais)
5. **Tempo de Treinamento**: 3000 épocas podem ser computacionalmente caras

---

## 13. Possíveis Melhorias Futuras

1. **Data Augmentation Avançada**: Rotação, escala, distorções temporais
2. **Ensemble Methods**: Combinação de múltiplos modelos
3. **Transfer Learning**: Pré-treino em datasets maiores
4. **Attention Visualization**: Visualizar quais frames são mais importantes
5. **Multi-modal**: Incorporar áudio além de vídeo
6. **Real-time Inference**: Otimização para inferência em tempo real

---

## Conclusão

Este projeto representa uma implementação completa e bem estruturada de reconhecimento de emoções faciais usando arquiteturas Transformer modernas. O pipeline desde a extração até a avaliação é robusto, documentado e segue boas práticas de machine learning. A combinação de landmarks faciais, features temporais derivadas e arquitetura baseada em atenção resulta em um sistema capaz de capturar padrões sutis em expressões faciais para classificação emocional precisa.

---

**Documento gerado em**: 2024
**Versão do Projeto**: Baseada em Action Transformer (AcT)
**Dataset**: RAVDESS
**Modelo Principal**: EmoT (Emotion Transformer)

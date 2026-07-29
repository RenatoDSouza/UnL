# Plano detalhado de implementação científica — versão 3

## 1. Objetivo deste documento

Este documento propõe uma terceira versão metodologicamente mais rigorosa do projeto de *Quantum Federated Learning* (QFL) e *federated machine unlearning* com SHAP e Matriz de Informação de Fisher Quântica (QFIM). O objetivo não é apenas fazer o código executar, mas produzir resultados auditáveis, reproduzíveis e defensáveis em artigo científico.

A implementação sugerida deve resolver cinco limitações centrais observadas no projeto atual:

1. a avaliação global utiliza dados de treinamento e, portanto, não mede generalização;
2. o produto cartesiano entre encodings e seeds é tratado informalmente como um grid, mas não existe um `GridSearch` formal;
3. não há separação entre validação para seleção de hiperparâmetros e teste final;
4. a inferência estatística é inadequada para poucas seeds e inexistente para uma única execução;
5. os métodos de unlearning podem terminar com zero passos e ainda assim serem registrados como bem-sucedidos.

O resultado esperado da versão 3 é um pipeline com quatro etapas independentes:

1. preparação determinística dos dados;
2. busca de hiperparâmetros apenas no conjunto de validação;
3. treinamento confirmatório da configuração selecionada;
4. avaliação de unlearning contra o padrão-ouro de retreinamento completo.

## 2. Escopo científico recomendado

### 2.1 Questões de pesquisa

As questões devem ser declaradas antes da execução dos experimentos:

- **RQ1 — treinamento:** qual encoding quântico apresenta melhor desempenho de validação federada, considerando simultaneamente poder preditivo, estabilidade entre clientes e custo computacional?
- **RQ2 — robustez:** a configuração escolhida mantém desempenho em seeds, clientes e partições não observadas durante a seleção?
- **RQ3 — unlearning:** o método SHAP + QFI aproxima o modelo original do modelo retreinado sem o cliente removido?
- **RQ4 — privacidade:** o unlearning reduz a capacidade de ataques de inferência de pertinência sem degradar excessivamente os clientes mantidos?
- **RQ5 — eficiência:** SHAP + QFI oferece uma relação entre qualidade de remoção e custo computacional superior ao retreinamento completo e aos baselines de ablação?

### 2.2 Hipóteses confirmatórias

Exemplos de hipóteses que podem ser pré-especificadas:

- **H1:** a configuração selecionada pelo grid supera o baseline clássico na métrica primária de validação ou apresenta desempenho equivalente com menor custo;
- **H2:** após o unlearning, a distância funcional até o modelo retreinado é menor do que antes do unlearning;
- **H3:** a perda de desempenho no conjunto retido permanece abaixo de uma margem prática definida previamente;
- **H4:** o MIA AUC após o unlearning se aproxima do MIA AUC do retreinamento completo.

As margens de equivalência devem ser definidas antes dos resultados. Valores iniciais razoáveis para testes de desenvolvimento são 0,02 para balanced accuracy e 0,02 para MIA AUC, mas a versão final deve justificá-los com base na literatura e na variabilidade piloto.

## 3. Arquitetura de experimentos proposta

```text
dados brutos FEMNIST
        |
        v
split por writer_id: treino / validação / teste
        |
        +--> GridSearch: treino + validação, várias seeds
        |         |
        |         v
        |   best_config.json + tabela completa
        |
        +--> treinamento confirmatório com best_config
                  |
                  v
          teste federado bloqueado
                  |
                  v
      original --> unlearning --> avaliação
           \--> retreinamento completo --/
```

O conjunto de teste deve permanecer bloqueado durante o `GridSearch`. Nenhuma decisão de hiperparâmetro, limiar, número de passos ou seleção de encoding pode usar resultados de teste.

## 4. Estrutura de arquivos sugerida

```text
src/qfl/
├── data/
│   ├── femnist.py
│   └── splits.py                 # novo
├── evaluation/
│   ├── __init__.py               # novo
│   ├── predictive.py             # novo
│   ├── privacy.py                # novo
│   ├── unlearning.py             # novo
│   └── statistics.py             # novo
├── experiments/
│   ├── pipeline.py
│   ├── grid_search.py             # novo
│   ├── confirmatory.py            # novo
│   └── schemas.py                 # novo
├── federated/
│   ├── client.py
│   ├── strategy.py
│   └── hybrid_unlearning.py
└── utils/
    ├── provenance.py              # novo
    └── seed.py

experiments/
├── qfl_grid_search/
│   ├── configs/grid_v3.yaml       # novo
│   ├── scripts/run_grid_search.py # novo
│   └── outputs/
├── qfl_training/
│   └── configs/confirmatory_v3.yaml
└── qfl_unlearning_qfi/
    └── configs/unlearning_v3.yaml

tests/
├── test_data_splits.py            # novo
├── test_grid_search.py            # novo
├── test_evaluation_metrics.py     # novo
├── test_statistics.py             # novo
└── test_unlearning_effectiveness.py # novo
```

## 5. Etapa 1 — divisão correta dos dados

### 5.1 Requisito principal

O projeto deve retornar, para cada cliente, três conjuntos distintos:

- `x_train`, `y_train`;
- `x_val`, `y_val`;
- `x_test`, `y_test`.

Quando possível, escritores devem ser separados entre os conjuntos. Isso evita vazamento de identidade caligráfica: imagens do mesmo escritor não devem aparecer no treino e no teste.

### 5.2 Novo contrato de dados

Em `src/qfl/data/splits.py`, criar:

```python
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class ClientDatasetSplit:
    client_id: str
    x_train: np.ndarray
    y_train: np.ndarray
    x_val: np.ndarray
    y_val: np.ndarray
    x_test: np.ndarray
    y_test: np.ndarray
    writer_ids_train: np.ndarray | None = None
    writer_ids_val: np.ndarray | None = None
    writer_ids_test: np.ndarray | None = None
```

Implementar validação explícita:

```python
def validate_no_writer_leakage(split: ClientDatasetSplit) -> None:
    groups = [
        set(split.writer_ids_train or []),
        set(split.writer_ids_val or []),
        set(split.writer_ids_test or []),
    ]
    if groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2]:
        raise ValueError(f"Writer leakage detected for {split.client_id}")
```

Na implementação real, evitar `array or []`, que é ambíguo para NumPy; o trecho acima ilustra a regra. Usar verificações explícitas contra `None`.

### 5.3 Seeds separadas

Substituir uma única `seed` por:

```yaml
seeds:
  data_split: 2026
  model_initialization: [42, 43, 44, 45, 46]
  client_sampling: [142, 143, 144, 145, 146]
  mia_attack: [242, 243, 244, 245, 246]
```

A `data_split` deve permanecer fixa durante a comparação pareada das configurações. Assim, cada hiperparâmetro é avaliado sobre exatamente as mesmas amostras.

### 5.4 Pré-processamento sem vazamento

Qualquer normalização, PCA ou seleção de features deve ser ajustada somente em `x_train`. O transformador ajustado é então aplicado a validação e teste.

Registrar no artefato:

- classes incluídas;
- número de escritores por split;
- amostras por cliente e por classe;
- proporção da classe positiva;
- checksum dos índices de cada split;
- seed de particionamento.

## 6. Etapa 2 — avaliação global correta

### 6.1 Alteração em `FederatedTrainingRun`

Atualmente, a avaliação global usa a concatenação de `x_train`. Alterar `src/qfl/federated/strategy.py` para aceitar um conjunto de avaliação explícito:

```python
@dataclass
class FederatedTrainingRun:
    server: FederatedServer
    clients: list[FederatedClient]
    evaluation_split: str = "validation"
    eval_cap: int | None = None
    fail_on_metric_error: bool = True
```

Criar um coletor:

```python
def collect_evaluation_data(clients, split: str):
    if split == "validation":
        xs = [client.x_val for client in clients]
        ys = [client.y_val for client in clients]
    elif split == "test":
        xs = [client.x_test for client in clients]
        ys = [client.y_test for client in clients]
    else:
        raise ValueError("Evaluation split must be validation or test")
    return np.concatenate(xs), np.concatenate(ys)
```

Durante desenvolvimento e experimentos científicos, uma falha em métrica obrigatória deve invalidar a execução. Não capturar genericamente toda `Exception` e continuar como se o resultado fosse válido. O resumo deve conter:

```json
{
  "status": "completed",
  "metrics_valid": true,
  "failure_reason": null
}
```

Se `metrics_valid=false`, a execução não participa do ranking.

### 6.2 Métricas preditivas

Implementar em `src/qfl/evaluation/predictive.py`:

- `accuracy`;
- `balanced_accuracy`;
- `roc_auc`;
- `f1`;
- `precision` e `recall`;
- `log_loss`;
- `brier_score`;
- matriz de confusão;
- calibração esperada, opcionalmente ECE;
- as mesmas métricas por cliente.

A métrica primária recomendada para seleção é `balanced_accuracy`, porque o FEMNIST federado pode apresentar desbalanceamento entre clientes. ROC-AUC deve ser secundária, pois pode ser instável quando um cliente possui poucas observações de uma classe.

### 6.3 Macro e microagregação

Reportar duas visões:

- **micro:** todas as observações concatenadas, dando maior peso a clientes maiores;
- **macro:** média da métrica calculada separadamente por cliente, dando o mesmo peso a cada cliente.

Reportar também o pior cliente:

```python
worst_client_balanced_accuracy = min(per_client_balanced_accuracy.values())
```

Isso evita selecionar um modelo aparentemente bom que sacrifica um cliente minoritário.

## 7. Etapa 3 — GridSearch científico da versão 3

### 7.1 Distinção conceitual

- **Hiperparâmetros:** valores que o grid compara e seleciona;
- **seeds:** replicações da mesma configuração;
- **rodadas federadas:** trajetória de treinamento;
- **teste:** avaliação final que não participa da seleção.

Seeds não devem aparecer como candidatos no ranking. Cada candidato é avaliado em todas as seeds e recebe um resultado agregado.

### 7.2 Grid inicial recomendado

Evitar um grid excessivo na primeira execução, porque circuitos quânticos tornam o custo combinatório muito alto. Usar duas fases.

#### Fase A — triagem

```yaml
experiment_name: qfl_grid_v3_screening
selection_split: validation
primary_metric: macro_balanced_accuracy
selection_rule: one_standard_error

fixed:
  num_clients: 5
  feature_mode: binary
  n_features: 8
  max_samples_per_client: 120
  num_rounds: 10
  local_epochs: 4

grid:
  encoding: [angle, iqp, reupload]
  num_layers: [2, 4]
  learning_rate: [0.05, 0.1, 0.2]
  data_reuploads: [1, 2]

replications:
  initialization_seeds: [42, 43, 44]
```

Para `angle` e `iqp`, `data_reuploads` pode ser ignorado ou fixado em 1. O gerador deve deduplicar combinações semanticamente equivalentes.

Essa fase produz, aproximadamente, 42 configurações únicas em vez de gerar combinações redundantes.

#### Fase B — refinamento

Selecionar as três a cinco configurações mais promissoras e executar:

```yaml
fixed:
  num_rounds: 20
  max_samples_per_client: 120

replications:
  initialization_seeds: [42, 43, 44, 45, 46]

refine:
  learning_rate_multiplier: [0.5, 1.0, 1.5]
  local_epochs: [4, 8]
```

Somente depois do refinamento selecionar a configuração confirmatória.

### 7.3 Dataclasses

Em `src/qfl/experiments/schemas.py`:

```python
@dataclass(frozen=True)
class CandidateConfig:
    candidate_id: str
    encoding: str
    num_layers: int
    learning_rate: float
    local_epochs: int
    data_reuploads: int
    num_rounds: int


@dataclass(frozen=True)
class TrialConfig:
    candidate: CandidateConfig
    initialization_seed: int
    data_split_seed: int
    client_sampling_seed: int


@dataclass(frozen=True)
class TrialResult:
    candidate_id: str
    seed: int
    status: str
    validation_metrics: dict[str, float]
    per_client_metrics: dict[str, dict[str, float]]
    learning_curve: list[dict[str, float]]
    duration_seconds: float
    circuit_evaluations: int | None
    peak_memory_mb: float | None
```

### 7.4 Orquestrador do grid

Em `src/qfl/experiments/grid_search.py`, implementar as seguintes funções puras sempre que possível:

```python
def expand_grid(payload: dict) -> list[CandidateConfig]: ...

def run_candidate(candidate, seeds, dataset) -> list[TrialResult]: ...

def aggregate_candidate(trials: list[TrialResult]) -> dict: ...

def rank_candidates(candidate_summaries: list[dict], rule: str) -> list[dict]: ...

def select_best_candidate(ranking: list[dict]) -> dict: ...
```

Cada `candidate_id` deve ser determinístico, por exemplo:

```text
enc=reupload__layers=4__lr=0.1__epochs=4__reuploads=2__rounds=10
```

O processo deve permitir retomada: se o arquivo de uma combinação e seed existe, está completo, possui o mesmo hash de configuração e `metrics_valid=true`, não executar novamente.

### 7.5 Regra de seleção

Não selecionar simplesmente a maior média observada. Recomenda-se a regra de um erro-padrão:

1. identificar a maior média da métrica primária;
2. calcular seu erro-padrão;
3. considerar elegíveis configurações dentro de um erro-padrão da melhor;
4. entre as elegíveis, escolher, nesta ordem:
   - menor número de parâmetros;
   - menor duração mediana;
   - menor variabilidade entre seeds;
   - melhor desempenho do pior cliente.

Isso reduz o risco de escolher uma configuração complexa por uma diferença pequena e instável.

### 7.6 Saídas obrigatórias

```text
outputs/grid_v3/
├── manifest.json
├── trials/
│   └── <candidate_id>__seed=<seed>.json
├── candidate_summary.csv
├── candidate_summary.json
├── ranking.csv
├── best_config.json
├── failures.json
└── learning_curves.csv
```

O `candidate_summary.csv` deve conter pelo menos:

```text
candidate_id
encoding
num_layers
learning_rate
local_epochs
data_reuploads
num_parameters
num_valid_trials
macro_balanced_accuracy_mean
macro_balanced_accuracy_sd
macro_balanced_accuracy_ci95_low
macro_balanced_accuracy_ci95_high
micro_roc_auc_mean
global_loss_mean
worst_client_balanced_accuracy_mean
duration_median
circuit_evaluations_mean
rank
selected
```

## 8. Estatística do GridSearch

### 8.1 Resumo por configuração

Com cinco ou mais seeds, calcular:

- média;
- desvio-padrão amostral (`ddof=1`);
- mediana;
- mínimo e máximo;
- intervalo de confiança t de Student;
- coeficiente de variação quando fizer sentido.

Não produzir um IC95% degenerado quando houver somente uma execução. Nesse caso:

```json
{
  "mean": 0.79,
  "sd": null,
  "ci95_low": null,
  "ci95_high": null,
  "n": 1,
  "uncertainty_estimable": false
}
```

### 8.2 Comparações pareadas

Como todas as configurações usam os mesmos splits e seeds, comparar candidatos de forma pareada. Para duas configurações A e B, calcular por seed:

\[
d_s = M_{A,s} - M_{B,s}.
\]

Reportar média da diferença, IC95% e tamanho de efeito pareado. Se forem realizados muitos contrastes, corrigir p-valores pelo método de Holm. Para poucos seeds ou distribuição assimétrica, usar bootstrap pareado ou teste de permutação pareado.

P-valores não devem ser o único critério. Reportar sempre magnitude e incerteza da diferença.

### 8.3 Viés da busca

O desempenho de validação da configuração vencedora é otimista porque ela foi escolhida entre muitas alternativas. A estimativa científica final deve vir do conjunto de teste bloqueado ou de validação aninhada.

Para o custo atual do projeto, recomenda-se:

1. grid em treino/validação;
2. congelamento de `best_config.json`;
3. avaliação única no teste com seeds confirmatórias.

## 9. Etapa 4 — treinamento confirmatório

O script `experiments/qfl_training/scripts/run_training.py` deve aceitar:

```bash
python experiments/qfl_training/scripts/run_training.py \
  --config experiments/qfl_training/configs/confirmatory_v3.yaml \
  --best-config experiments/qfl_grid_search/outputs/best_config.json \
  --evaluation-split test
```

O treinamento confirmatório deve:

1. carregar a configuração selecionada sem permitir alterações silenciosas;
2. executar seeds confirmatórias predefinidas;
3. avaliar apenas em teste;
4. salvar curvas completas por rodada;
5. registrar o melhor ponto por validação, se houver *early stopping*;
6. não escolher a melhor rodada usando o teste.

### 9.1 Métricas por rodada

Registrar:

- train loss local médio ponderado;
- validation loss ou test loss, conforme a fase;
- macro e micro balanced accuracy;
- ROC-AUC;
- dispersão entre clientes;
- norma da atualização global;
- norma média das atualizações locais;
- divergência entre clientes;
- duração da rodada;
- avaliações de circuito;
- memória máxima;
- learning rate efetivo.

### 9.2 Detecção de convergência

Adicionar critérios diagnósticos, sem misturá-los com o resultado científico:

- melhoria absoluta menor que `min_delta` por `patience` rodadas;
- gradiente ou atualização quase nula;
- loss não finito;
- crescimento explosivo da norma dos pesos;
- métricas obrigatórias ausentes.

O estado final deve diferenciar `completed`, `early_stopped`, `diverged` e `failed`.

## 10. Baselines necessários

Uma alegação de benefício quântico ou de utilidade prática exige comparadores adequados.

### 10.1 Treinamento

Adicionar pelo menos:

- regressão logística federada;
- MLP pequeno com número de parâmetros aproximadamente comparável;
- FedAvg sem componente quântico;
- preditor majoritário.

Comparar não apenas acurácia, mas custo, parâmetros, tempo e estabilidade.

### 10.2 Unlearning

Manter e formalizar:

- `no_unlearning`;
- `retrain_complete`, padrão-ouro operacional;
- `shap_only`;
- `qfi_only`;
- `shap_qfi`;
- opcionalmente uma atualização baseada apenas no gradiente clássico.

Todas as abordagens devem partir do mesmo checkpoint original e usar os mesmos conjuntos de auditoria.

## 11. Etapa 5 — implementação rigorosa do unlearning

### 11.1 Definição correta de sucesso

Sucesso não deve significar simplesmente reduzir a acurácia no cliente removido. Um modelo retreinado sem esse cliente ainda pode classificar corretamente suas amostras por generalização.

O objetivo central deve ser aproximar a função preditiva do modelo retreinado:

\[
D_{\mathrm{functional}} =
\frac{1}{N}\sum_i
\left|p_{\mathrm{unlearn}}(y=1\mid x_i)
-p_{\mathrm{retrain}}(y=1\mid x_i)\right|.
\]

Calcular essa distância separadamente em:

- forget set;
- retain set;
- conjunto de auditoria independente.

### 11.2 Função objetivo contínua

Substituir a distância baseada em acurácia discreta por uma função contínua. Exemplo:

```python
objective = (
    w_forget * abs(forget_loss - retrain_forget_loss)
    + w_retain * abs(retain_loss - retrain_retain_loss)
    + w_pred * mean_absolute_prediction_distance
    + w_reg * parameter_step_norm
)
```

Os pesos `w_*` devem ser fixados antes do teste. Não ajustá-los observando as métricas finais.

### 11.3 Relatório de cada passo

O backtracking deve registrar toda tentativa:

```json
{
  "step": 3,
  "proposed_lr": 0.1,
  "accepted": false,
  "objective_before": 0.081,
  "objective_after": 0.083,
  "forget_loss": 0.191,
  "retain_loss": 0.177,
  "prediction_distance": 0.034,
  "step_norm": 0.008,
  "rejection_reason": "objective_not_improved"
}
```

Se zero passos forem aceitos, o resultado deve ser `no_effect`, e não `completed_successfully`.

### 11.4 Critérios mínimos de eficácia

Para cada método mutante, exigir:

```python
changed_weights = np.linalg.norm(weights_after - weights_before) > weight_tolerance
improved_reference_distance = distance_after < distance_before - min_improvement
retain_damage_ok = retain_metric_drop <= retain_margin
```

Classificação sugerida:

- `effective`: melhora a distância e respeita a margem de retenção;
- `partially_effective`: melhora, mas viola a margem secundária;
- `no_effect`: não altera o modelo ou não melhora a distância;
- `harmful`: piora a distância ou causa dano excessivo ao retain set;
- `failed`: erro computacional ou métrica inválida.

### 11.5 QFIM

Antes da inversão ou pré-condicionamento, verificar:

- simetria numérica;
- autovalores;
- semidefinição positiva dentro de tolerância;
- posto efetivo;
- número de condição;
- efeito da regularização;
- proporção de autovalores truncados.

Registrar a QFIM antes e depois, mas não interpretar redução do traço como prova isolada de esquecimento. O traço descreve sensibilidade geométrica global e pode mudar por motivos não relacionados à contribuição do cliente removido.

## 12. Avaliação de privacidade

### 12.1 MIA sem vazamento

Os membros devem vir do conjunto efetivamente usado no treinamento. Os não membros devem vir de um conjunto não usado, com distribuição comparável de classes, escritores e dificuldade.

Evitar construir o ataque usando o mesmo conjunto empregado para calibrar seu limiar. Separar:

- dados para ajustar o ataque;
- dados para avaliar o ataque.

### 12.2 Métricas do ataque

Reportar:

- ROC-AUC;
- advantage = `TPR - FPR` no melhor limiar definido em validação;
- TPR em FPR fixos, por exemplo 1% e 10%;
- IC95% por bootstrap estratificado;
- número de membros e não membros;
- métricas separadas por classe e cliente quando houver amostra suficiente.

Um AUC próximo de 0,5 com intervalo amplo não prova privacidade. Deve ser interpretado como evidência inconclusiva.

## 13. Proveniência e reprodutibilidade

Criar `src/qfl/utils/provenance.py` para registrar:

- hash do commit Git;
- indicador de diretório de trabalho limpo/sujo;
- hash SHA-256 do YAML;
- hash dos índices dos splits;
- versões de Python, NumPy, PennyLane, lightning e CUDA;
- nome real do dispositivo PennyLane;
- modelo da GPU;
- seeds separadas;
- data/hora UTC;
- duração;
- hostname anonimizado ou identificador do ambiente;
- status da execução.

Dependências devem ser congeladas em um arquivo de lock ou snapshot de ambiente. Especificações como `numpy>=1.24` não garantem repetibilidade futura.

Nunca sobrescrever silenciosamente um resultado com configuração diferente. Usar diretórios identificados por `run_id` e hashes.

## 14. Testes a implementar

### 14.1 Dados

- ausência de sobreposição de índices entre treino, validação e teste;
- ausência de `writer_id` compartilhado quando o protocolo exigir separação por escritor;
- reprodutibilidade do split com a mesma seed;
- mudança do split com seed diferente;
- preservação da proporção de classes dentro da tolerância prevista;
- pré-processador ajustado somente no treino.

### 14.2 GridSearch

- expansão correta do grid;
- remoção de combinações redundantes;
- `candidate_id` determinístico;
- mesma seed e split para todos os candidatos pareados;
- ranking ignora trials inválidos;
- regra de um erro-padrão seleciona o candidato mais simples elegível;
- retomada não executa novamente trial completo;
- teste nunca é acessado pelo grid.

### 14.3 Métricas

- valores conhecidos para accuracy, balanced accuracy, AUC, F1 e Brier score;
- macro e microagregação em clientes desbalanceados;
- tratamento explícito de cliente com apenas uma classe;
- erro obrigatório se probabilidades forem não finitas;
- IC ausente para `n=1`;
- IC t correto para amostra pequena.

### 14.4 Modelo e QFI

- dimensões dos pesos nos três encodings;
- gradiente finito e não trivial;
- QFIM simétrica;
- autovalores maiores que `-tolerance`;
- convenção QFI = 4 × Fubini–Study em caso analítico;
- estabilidade da regularização;
- comportamento explícito para matriz singular.

### 14.5 Unlearning

Construir um dataset sintético determinístico no qual um cliente possua uma influência conhecida. Testar:

- pesos realmente mudam;
- pelo menos um passo é aceito no caso controlado;
- distância funcional ao retreinamento diminui;
- dano ao retain set permanece abaixo da margem;
- `no_unlearning` não é classificado como eficaz;
- execução com zero passos recebe `no_effect`;
- cliente inexistente gera erro claro;
- remoção de diferentes clientes;
- múltiplas remoções, se estiverem no escopo;
- comparação consistente entre `shap_only`, `qfi_only` e `shap_qfi`.

## 15. Critérios de aceite da versão 3

A versão 3 só deve ser considerada pronta para produzir resultados científicos quando todos os itens abaixo forem satisfeitos:

- [ ] treino, validação e teste são disjuntos e auditáveis;
- [ ] o grid não acessa o teste;
- [ ] seeds são replicações, não candidatos;
- [ ] todas as configurações comparadas usam os mesmos splits e seeds;
- [ ] falhas de métrica invalidam o trial;
- [ ] a configuração vencedora é salva com proveniência completa;
- [ ] há pelo menos cinco seeds na fase confirmatória;
- [ ] ICs não são fabricados para `n=1`;
- [ ] métricas macro, micro e por cliente são reportadas;
- [ ] há baseline clássico comparável;
- [ ] unlearning é comparado ao retreinamento completo;
- [ ] zero passos é registrado como `no_effect`;
- [ ] MIA usa membros e não membros independentes e balanceados;
- [ ] custo computacional e avaliações de circuito são reportados;
- [ ] artigo, YAML, código e resultados descrevem a mesma configuração;
- [ ] testes automatizados validam eficácia, e não apenas formato.

## 16. Ordem prática de implementação

### Fase 1 — validade dos dados e métricas

1. ampliar o contrato `FEMNISTSplit` para treino/validação/teste;
2. implementar testes de vazamento;
3. modificar `FederatedClient` para armazenar os três splits;
4. substituir a avaliação global em dados de treino por avaliação explícita;
5. adicionar métricas macro, micro e por cliente;
6. tornar falha de métrica explícita.

Essa fase deve ser concluída antes de executar novos experimentos, pois qualquer grid sobre a avaliação atual selecionaria configurações com base no próprio conjunto de treinamento.

### Fase 2 — GridSearch

1. criar schemas de candidato e trial;
2. criar expansão e deduplicação do grid;
3. implementar execução por candidato e seed;
4. salvar um JSON atômico por trial;
5. implementar agregação estatística;
6. implementar ranking e regra de um erro-padrão;
7. criar testes unitários do ranking e da retomada;
8. executar a triagem.

### Fase 3 — confirmação e baselines

1. congelar `best_config.json`;
2. executar cinco ou mais seeds confirmatórias;
3. adicionar regressão logística e MLP;
4. comparar de forma pareada;
5. avaliar uma única vez no teste;
6. gerar tabelas e curvas diretamente dos artefatos.

### Fase 4 — unlearning

1. implementar distância funcional ao retreinamento;
2. substituir objetivo discreto por objetivo contínuo;
3. registrar todas as tentativas do backtracking;
4. classificar `effective/no_effect/harmful`;
5. fortalecer testes sintéticos;
6. ampliar MIA e seus intervalos;
7. executar exclusão de mais de um cliente, um por vez.

### Fase 5 — publicação

1. atualizar o manuscrito com os parâmetros efetivamente executados;
2. distinguir análises confirmatórias e exploratórias;
3. reportar resultados negativos e trials com falha;
4. incluir limitações de simulação, redução de features e tamanho da amostra;
5. disponibilizar configuração, hashes e scripts de reprodução.

## 17. Exemplo de interpretação das métricas do grid

Uma tabela hipotética poderia mostrar:

| Candidato | Balanced accuracy macro | IC95% | Pior cliente | Duração mediana | Seleção |
|---|---:|---:|---:|---:|---|
| angle-L2-lr0.1 | 0,73 | [0,70; 0,76] | 0,65 | 220 s | elegível |
| reupload-L2-lr0.1-R2 | 0,74 | [0,71; 0,77] | 0,67 | 410 s | melhor média |
| angle-L4-lr0.1 | 0,735 | [0,69; 0,78] | 0,61 | 510 s | instável |

Nesse cenário, `reupload` possui a maior média, mas `angle-L2` pode ser selecionado pela regra de um erro-padrão se estiver estatisticamente próximo e for substancialmente mais simples e rápido. A decisão deve estar codificada antes de observar os valores, impedindo seleção subjetiva.

## 18. Conclusão

A mudança central da versão 3 é transformar o projeto de uma demonstração executável em um protocolo experimental. O `GridSearch` deve selecionar hiperparâmetros usando validação independente e replicações pareadas; o teste deve permanecer bloqueado; e o unlearning deve ser julgado por proximidade ao retreinamento, não por simples queda de acurácia.

Com essa implementação, o projeto poderá sustentar afirmações proporcionais à evidência. Ainda assim, resultados em simulação, com FEMNIST binário e representação comprimida, deverão ser apresentados como evidência de viabilidade e não como demonstração de vantagem quântica geral ou garantia formal de remoção.

# QFL Scientific Pipeline V3

Pipeline reproduzível de Quantum Federated Learning e machine unlearning com
SHAP e Matriz de Informação de Fisher Quântica sobre FEMNIST.

O protocolo completo possui um único ponto de entrada:

```bash
.venv/bin/python run_pipeline.py --run-id experimento-v3
```

Esse comando executa, em ordem:

1. grid de triagem exclusivamente em validação;
2. refinamento dos melhores candidatos;
3. congelamento da configuração vencedora;
4. confirmação com cinco seeds no teste bloqueado;
5. baselines majoritário, regressão logística e MLP;
6. `no_unlearning`, retreinamento completo, SHAP, QFI e SHAP + QFI;
7. agregação estatística, ranking, curvas e diagnóstico de saúde.

## Execução segura

Inspecionar o plano sem treinar:

```bash
.venv/bin/python run_pipeline.py --dry-run --run-id planejamento-v3
```

Validar todas as fases rapidamente em CPU:

```bash
.venv/bin/python run_pipeline.py --smoke --cpu --run-id smoke-v3
```

Retomar uma execução interrompida:

```bash
.venv/bin/python run_pipeline.py --run-id experimento-v3
```

A retomada reutiliza somente trials completos, válidos e com o mesmo hash. A
configuração principal está em
[`experiments/pipeline_v3.yaml`](experiments/pipeline_v3.yaml). Consulte
[`PIPELINE_V3.md`](PIPELINE_V3.md) para monitoramento, artefatos e interpretação.

## Resultados

Novas execuções são isoladas em:

```text
resultados/<run_id>/
├── manifest.json
├── config_snapshot.json
├── progress.json
├── screening/
├── refinement/
├── best_config.json
├── confirmatory/
└── summary.json
```

Resultados e pipelines anteriores foram preservados integralmente em
[`resultados_antigos`](resultados_antigos/README.md), acompanhados por manifesto
e checksum agregado. A pipeline V3 não lê esses artefatos históricos.

## Ambiente

- Python 3.10 ou superior;
- PennyLane e `pennylane-lightning`;
- GPU NVIDIA compatível com `lightning.gpu` para a execução científica;
- dependências de [`requirements.txt`](requirements.txt).

Instalação:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

Sem `--cpu`, o preflight exige que `lightning.gpu` seja criado com sucesso. Não
há fallback silencioso. Neste ambiente específico, o driver NVIDIA atual é
incompatível com o runtime CUDA instalado e precisa ser corrigido antes da
execução longa.

## Desenvolvimento

Código reutilizável fica em `src/qfl`; testes científicos e unitários ficam em
`tests`. Execute:

```bash
PYTHONPATH=src .venv/bin/pytest -q
```

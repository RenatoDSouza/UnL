# Pipeline científica V3

Toda a execução ativa usa um único ponto de entrada:

```bash
.venv/bin/python run_pipeline.py --config experiments/pipeline_v3.yaml
```

Os resultados são criados em `resultados/<run_id>/`. O `run_id` impresso no
manifesto identifica a execução. Para escolher um nome estável e facilitar a
retomada:

```bash
.venv/bin/python run_pipeline.py --run-id experimento-v3
```

Se o processo for interrompido, execute exatamente o mesmo comando. Trials
completos, válidos e com o mesmo hash são reutilizados. Um hash diferente no
mesmo `run_id` interrompe a execução em vez de misturar configurações.

## Validação antes da execução longa

Validar plano sem treinar:

```bash
.venv/bin/python run_pipeline.py --dry-run --run-id planejamento-v3
```

Executar todas as fases com uma seed, poucas amostras e uma rodada:

```bash
.venv/bin/python run_pipeline.py --smoke --cpu --run-id smoke-v3
```

`--cpu` é uma autorização explícita para usar CPU. Sem essa opção, a pipeline
falha no preflight se `lightning.gpu` não puder ser criado.

## Fases

1. triagem no conjunto de validação;
2. refinamento dos candidatos mais promissores;
3. congelamento de `best_config.json`;
4. confirmação no teste bloqueado;
5. baselines clássicos, retreinamento e métodos de unlearning;
6. agregação estatística e diagnóstico de saúde.

O conjunto de teste só é acessado depois que `best_config.json` foi escrito.

## Monitoramento

O arquivo abaixo é atualizado atomicamente após cada trial:

```bash
watch -n 10 'sed -n "1,200p" resultados/experimento-v3/progress.json'
```

Campos principais:

- `completed` / `total`: progresso da fase;
- `median_duration_seconds`: mediana observada por trial;
- `eta_seconds`: previsão recalculada com a mediana;
- `last_trial_status`: deve permanecer `completed`;
- `updated_at_utc`: detecta processo parado.

Ao final, `summary.json` contém `valid_trial_rate`, validade das cinco seeds
confirmatórias e a taxa de eficácia do `shap_qfi`. Trials individuais,
curvas, falhas, rankings e configurações selecionadas permanecem nas pastas de
cada fase.

Resultados anteriores estão preservados em `resultados_antigos/` e nunca são
lidos pela pipeline V3.

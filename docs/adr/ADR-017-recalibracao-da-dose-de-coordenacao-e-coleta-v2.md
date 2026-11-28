# ADR-017: Recalibração da dose de coordenação e coleta confirmatória v2

- **Status:** Proposed (implementado na branch `feat/coordination-protocols-v2`; texto aguardando
  revisão final antes de passar a Accepted)
- **Data:** 2026-11-09
- **Autor:** Gabriela Zuppardo
- **Altera:** ADR-014 (protocolo confirmatório), no que toca ao desenho congelado e à regra de que o
  prompt não muda depois do resultado
- **SQ relacionada:** SQ2 (efeito da coordenação), SQ3 (padrões de falha na interação)

## Contexto

A coleta confirmatória v1 (n=401, ES/ES, `qwen2.5:7b`, 18 e 19/10/2026; código em `100eee8`, ver a
nota de rastreabilidade do ADR-015) mostrou que **o tratamento do P3 não foi aplicado**:

| Braço | Dado da v1 | Causa |
|---|---|---|
| P3 | 0 pedidos do mediador (0 conflitos, 0 inflação de Must; Must em 49%) | As regras do mediador (`pipeline/mediation.py`) só disparam com categoria NFR crítica em Could/Won't, ou Must acima de 60%. O priorizador deu M 195, S 186, C 17, nenhum W, e nenhum Could em categoria crítica |
| P2 | 6 pedidos de reclassificação em 398 episódios (4 aceites, 1 recusa, 1 falha) | A ação estava disponível em todos os episódios e o agente raramente a escolheu |

Pelo portão do ADR-015, o veredito é P0 `minimal`, P2 `supported` e P3 `not_supported`. Na prática, os
três protocolos quase não diferem em interação, e os contrastes P2−P0 e P3−P0 medem sobretudo ruído.

**Reconhecimento.** A análise histórica de espaço de atuação do mediador
(`experiments/analyze_coordination_power.py`, saída de 20/09/2026, anterior ao congelamento do desenho
em 18/10) sobre execuções antigas de workflow não agentic já sugeria pouco espaço para as regras
originais com o `qwen2.5:7b`: nas 8 execuções com esse modelo, Must ficou entre 32% e 48% (nenhuma acima
dos 60%), e o `pipeline` teve 0 conflitos em inglês e 2 em português (teto de efeito de 0,3% dos itens
no caso português). Com outros modelos a regra teria atuado: 19 das 29 execuções analisadas passaram de
60% de Must. O desenho confirmatório foi congelado sem incorporar essa sugestão, de modo que o resultado
do P3 era plausível de antever, embora a evidência fosse indireta (workflow, não os agentes ReAct sobre o
PrioReSpa). A mudança desta v2 corrige isso, e a v1 é reportada com essa ressalva.

Distinção usada aqui (ADR-014, verificação de manipulação): **ação indisponível é problema de
implementação; ação disponível e não usada é resultado.** No P3 o canal existe, mas a regra que o aciona
não produziu nenhuma mensagem, ou seja, a dose do tratamento foi nula **por construção da regra**, e não
por escolha de um agente. No P2 a escolha foi do agente.

## Decisão

1. **A v1 passa a ser piloto.** Os resultados ficam preservados (`D:\mas4re_piloto_v1\` e backup em
   `.zip`; análises agregadas em `experiments/results/analysis/`, commit `05563a9`) e são **reportados**
   na dissertação como piloto, com o motivo da mudança.
2. **Nova regra do mediador no P3**, acrescentada às duas existentes (conflito crítico; Must acima de
   60%, referência DSDM), que permanecem:
   - **`low_confidence`**: o mediador pede reconsideração dos `k` itens de **menor confiança do
     classificador** no lote, com `k = ceil(0,05 × N)`, N = itens priorizados no lote (20 para N=398).
   - Ordem: confiança crescente; empate resolvido por `requirement_id` (determinístico, sem usar
     rótulos de referência nem a prioridade decidida).
   - Precedência entre regras: conflito, depois inflação, depois `low_confidence`; um pedido por item;
     teto `max_requests=25` (já existente), com `capped` registrado.
   - O parâmetro `k` (5%) é **fixado aqui, antes da coleta**, e não é ajustado depois. Não foi escolhido
     olhando um limiar sobre os resultados da v1.
3. **Todos os braços são reexecutados no mesmo commit** (P0, P0 repetido, P2, P3 e o controle
   `pipeline`), como exige o ADR-015.
4. **Nova versão do desenho** em `experiments/configs/confirmatory.yml` (`version: 2`), com os parâmetros
   do mediador congelados. O hash do spec muda, então o analisador ignora a v1 como confirmatória
   (comportamento já descrito no ADR-014).
5. **Limites do portão (ADR-015) inalterados**: `min_requests_p2_p3`, entropia, orçamento e conformidade
   não são relaxados nem endurecidos depois de ver os dados.
6. **Regra de parada: sem terceira iteração.** Se a v2 ainda mostrar pouca interação (em especial no
   P2), isso é o resultado final do estudo.

## Prompt do P2: inalterado (decidido em 2026-11-09)

O ADR-014 diz: *"Aceite ou recusa zero é resultado; o prompt não é alterado depois de ver o resultado."*
A v1 mostrou 1,5% de uso do pedido no P2. Esta v2 **mantém o prompt do P2 como está** e preserva a
cláusula: o uso baixo do pedido é resultado de um agente autônomo (ação disponível e não usada).

Alternativas descartadas:

- Dar um critério de decisão no prompt (`prompts/v3`): exigiria revogar a cláusula acima depois de ver o
  resultado, o que expõe o estudo à crítica de ajuste pós-resultado.
- Obrigar o pedido em certos casos: remove a autonomia e enfraquece a alegação de sistema multiagente.

Consequência assumida: o P2 pode continuar quase igual ao P0 em interação. Se for o caso, é o resultado,
e a regra de parada (item 6) impede nova iteração.

## Consequências

- **O portão `channel_used` do P3 passará por construção** (a regra gera cerca de 20 pedidos em
  qualquer lote). Passar nesse critério **não** demonstra efeito do mediador. O que a v2 mede são os
  **comportamentos**: taxa de aceite e recusa do priorizador, mudança de decisão e concordância com a
  referência antes e depois (`decisions.jsonl`), custo da coordenação e falhas de interação.
- **Calibração sobre os mesmos dados.** A regra foi motivada pelo resultado da v1, no mesmo benchmark.
  O confirmatório é um censo (N=401) e não há conjunto reservado. Isso é limitação declarada.
- **Validade da confiança.** A confiança do classificador é autorrelatada pelo modelo e quase constante
  (mínimo 0,80, mediana 0,90 na v1). A regra seleciona basicamente os itens abaixo da moda. Não se
  afirma que a confiança seja calibrada.
- **O mediador continua sendo código do ambiente**, não agente LLM (ADR-013). O P3 segue sendo "dois
  agentes mais regras do ambiente".
- **Sensibilidade a `k`** (por exemplo 10%) pertence ao estudo exploratório (ADR-016), nunca ao
  confirmatório.
- **Custo:** o mediador envia mais pedidos e o priorizador responde a cada um; o custo de coordenação
  do P3 sobe e é reportado separadamente (ADR-015, item 4).
- **Reprodutibilidade:** as execuções v2 devem ser feitas com a árvore commitada. Pendência de
  implementação, fora deste ADR: gravar o estado da árvore e o hash do código no manifesto.

- **Estudo exploratório (ADR-016) preservado.** A regra nova fica **desligada por padrão** na função do
  mediador e só o spec confirmatório v2 a liga. Assim `x1` a `x4`, inclusive o `x2-mediator-active`
  (Must em 0,40), continuam medindo o que declaram, sem a regra nova misturada.

## Arquivos previstos (somente após aprovação do plano de implementação)

`pipeline/mediation.py`, `pipeline/nodes/protocol_nodes.py`, `pipeline/protocols.py`,
`prompts/v2/mediation.py` (evidência da nova regra em PT, EN e ES), `experiments/strategy.py`,
`experiments/confirmatory.py`, `cli/main.py`, `experiments/configs/confirmatory.yml`,
`tests/unit/test_protocols.py`, `tests/unit/test_agentic_strategy.py`. Os prompts dos agentes
(`prompts/v2/agent_*`) **não mudam**.

## Referências

- ADRs: ADR-011, ADR-013, ADR-014, ADR-015, ADR-016
- Literatura (conferir nas fontes): FIPA SC00026 (2002); Malone & Crowston (1994); Wohlin et al. (2024);
  Cemri et al. (2025). A referência de 60% para Must vem da diretriz do DSDM (Clegg & Barker, 1994).

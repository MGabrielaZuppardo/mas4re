# Architecture Decision Records — mas4re

Registro de decisões arquiteturais. Cada ADR é imutável após `Accepted`;
mudanças posteriores entram via novo ADR que marca o anterior como `Superseded by`.

| #   | Título                                                | Status   | Data       | SQ   |
|-----|-------------------------------------------------------|----------|------------|------|
| 000 | [Adoção de ADRs](ADR-000-adocao-de-adrs.md)           | Accepted | 2026-05-10 | infra |
| 001 | [BaseAgent genérico](ADR-001-base-agent-generic.md)   | Accepted | 2026-05-10 | infra |
| 002 | [DI via construtor](ADR-002-di-via-construtor.md)     | Accepted | 2026-05-10 | infra |
| 003 | [Taxonomia de falhas SQ3](ADR-003-failure-taxonomy.md)| Accepted | 2026-05-10 | SQ3  |
| 004 | [Strategy + Runner](ADR-004-strategy-runner.md)       | Accepted | 2026-05-16 | SQ2  |
| 005 | [Orquestração LangGraph](ADR-005-langgraph.md)        | Accepted | 2026-05-16 | SQ2  |
| 006 | [Logging estruturado](ADR-006-logging.md)             | Accepted | 2026-05-10 | infra |
| 007 | [Idiomas EN/PT](ADR-007-idiomas.md)                   | Accepted | 2026-05-10 | infra |
| 008 | [Credenciais condicionais](ADR-008-credenciais-condicionais.md) | Accepted | 2026-05-10 | infra |
| 009 | [Estratégia de coordenação condicional](ADR-009-estrategia-coordenacao-condicional.md) | Accepted | 2026-09-14 | SQ2 |
| 011 | [Agentes agentic: memória, planejamento, ferramentas](ADR-011-agentes-agentic-memoria-planejamento-ferramentas.md) | Accepted | 2026-09-14 | SQ2 |
| 012 | [Agentes autônomos (laço ReAct) com mensagens tipadas](ADR-012-agentes-react-mensagens-tipadas.md) | Accepted | 2026-09-20 | SQ2 |
| 013 | [Protocolos de coordenação P0/P2/P3 e dataset PrioReSpa](ADR-013-protocolos-de-coordenacao-e-priorespa.md) | Accepted | 2026-10-17 | SQ2/SQ3 |
| 014 | [Protocolo confirmatório dos protocolos de coordenação](ADR-014-protocolo-confirmatorio.md) | Accepted | 2026-10-18 | SQ2/SQ3 |
| 015 | [Evidência de arquitetura multiagente no código](ADR-015-evidencia-de-arquitetura-multiagente.md) | Accepted | 2026-10-18 | SQ2/SQ3 |
| 016 | [Estudo exploratório separado do desenho confirmatório](ADR-016-estudo-exploratorio-separado.md) | Accepted | 2026-10-19 | SQ2/SQ3 |
| 017 | [Recalibração da dose de coordenação e coleta confirmatória v2](ADR-017-recalibracao-da-dose-de-coordenacao-e-coleta-v2.md) | Proposed | 2026-11-09 | SQ2/SQ3 |

Notas:
- Não existe ADR-010: a numeração é sequencial e nunca reusada, e o número ficou sem uso.
- A coluna SQ segue a numeração usada até o ADR-017 (a dos artigos e do enquadramento centrado em
  protocolos de coordenação). O reposicionamento da dissertação, com a comparação entre arquiteturas
  no centro, será registrado em um ADR próprio, e os pontos que ele substituir entrarão como
  `Superseded by`.

## Convenções
- **Nome do arquivo:** `ADR-NNN-slug-kebab-case.md`
- **Numeração:** sequencial, nunca reusada
- **Imutabilidade:** ADR aceito não se edita; cria-se um novo que o supersede
- **Template:** [`_template.md`](_template.md)

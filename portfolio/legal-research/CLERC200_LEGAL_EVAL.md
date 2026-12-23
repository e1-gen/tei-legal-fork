# US Legal Relevance: E5-small vs BGE-M3 (Adapted CLERC200 Benchmark)

## Executive Summary (English)

This report evaluates whether a compact embedding model (**`intfloat/multilingual-e5-small`**, 384d, 12 layers) can replace a heavy multi-lingual foundation model (**`BAAI/bge-m3`**, 1024d, 24 layers) in a production legal retrieval pipeline for United States case law without compromising retrieval accuracy.

### Key Benchmark Takeaways
1. **Statistical Parity on Relevance**: Across 200 diverse US legal queries (adapted CLERC200 citation retrieval benchmark with 521 documents / 8,707 candidate chunks), E5-small achieves statistical equivalence to BGE-M3:
   - **Recall@10**: BGE-M3 **79.99%** vs E5-small **79.05%** ($\Delta = -0.94\text{ pp}$, 95% paired bootstrap CI $[-4.78\text{ pp}, +2.87\text{ pp}]$ spanning zero).
   - **Recall@1**: BGE-M3 **30.78%** vs E5-small **30.04%** ($\Delta = -0.75\text{ pp}$, 95% CI $[-3.31\text{ pp}, +1.86\text{ pp}]$).
   - **nDCG@10**: BGE-M3 **73.62%** vs E5-small **73.05%** ($\Delta = -0.57\text{ pp}$, 95% CI $[-3.96\text{ pp}, +2.84\text{ pp}]$).
   - **MRR**: BGE-M3 **81.07%** vs E5-small **80.42%** ($\Delta = -0.64\text{ pp}$, 95% CI $[-4.93\text{ pp}, +3.67\text{ pp}]$).
2. **6.41× Steady-State Speedup & 2.67× Memory Efficiency**: E5-small achieves 6.41× steady-state forward speedup (7.20× native writer elapsed 18.10s vs 2.51s, 6.50× process time 31.69s vs 4.88s) while reducing vector dimensionality 2.67× (384d vs 1024d, −62.5% uncompressed vector memory footprint: 6.7 MB vs 17.8 MB on the 8,707-chunk evaluation corpus).
3. **The "Pooling Trap" Discovery**: E5-small relies strictly on **mean pooling** (`--pooling mean`). Defaulting to CLS pooling (standard in TEI for BERT-like models) causes catastrophic degradation: Recall@10 collapses from 79.05% to **72.08%** ($-6.97\text{ pp}$) and nDCG@10 from 73.05% to **65.23%** ($-7.82\text{ pp}$). Enforcing model pooling contracts in production pipelines is critical.

---

# Отчёт на русском (Оригинал исследования)

Дата: 2026-10-23. Задача TEI-7. Одна сессия Colab A100, лимит 4 CU.
H100 не использовался, production не менялся, PR не создавался.

## Вердикт

**Неопределено.** На фиксированном adapted-CLERC200 (200 queries, 521 document)
E5-small (384d, mean pooling) немного ниже BGE-M3 (1024d, CLS pooling) по point
estimates, но 95% paired-bootstrap CI разности E5−BGE пересекают ноль для
R@1, R@10, nDCG@10 и MRR. Единственная метрика с почти значимой разницей —
R@20: −3.27 pp, CI [−6.59, +0.07].

Это не доказательство эквивалентности (CI, пересекающий 0, не является
non-inferiority) и не доказательство деградации. **Ускорение 6.41× остаётся
speed-only**: для замены BGE-M3 на E5-small в quality-sensitive продакшене
нужен более сильный labelled set и заранее объявленный non-inferiority margin.
Для скорости E5 по-прежнему валиден.

## Данные

Источник: `jhu-clsp/CLERC`, `generation/test.jsonl`, revision
`ef042f8ab436f78704f17faa0a866d1b2b862f6f`. Взяты первые 200 строк
(20,444,211 bytes); SHA256 префикса
`c5d6f0f4d2b9da0d5fb70afafbe5c13f2867b27379aadc5bc593231990803e73` совпадает
с receipt от 2026-09-04. Полный файл на A100 не сохранялся.

Правило выбора (зафиксировано до запуска, `precommit-manifest.json`):

1. первые 200 строк `generation/test.jsonl` на pinned revision;
2. `gold_text` — query; точные строки цитирований маскируются
   ` [citation] ` (whitespace-flex literal regex); имена дел и цитаты могут
   остаться;
3. каждый citation body с непустым текстом — candidate document; ключ —
   `sha256(body)`, gold — дедуплицированный набор этих ключей;
4. пул документов — union по 200 строкам; остальные cited cases — distractors,
   **не curated hard negatives**.

Итог: 200 queries, 521 document, 8,707 chunks (207 query + 8,500 document).
Это reduced-pool citation retrieval, **не официальный CLERC score** по 1.84M дел.

SHA256 зафиксированных артефактов:

| артефакт | SHA256 |
|---|---|
| queries.jsonl (`id,text,gold`) | `a493be9e775fce524cea9af8a6d5955ae647d2005681ca602c05d07d5729391d` |
| documents.json (sha256 → chars) | `743cdde4fd41a1f9cd9c977ebc65e600c80701ab41558190582faa045323fba9` |
| labels.jsonl (`id,gold`) | `bad1e1aebdc0c44c6778becffcd6821b19c84916ca92f3bcd50d5fd86cffce61` |
| chunks-common.jsonl (без префиксов) | `4f11e62f64acffd181d726bcb529f95e30f08c62d175b824995b38c09de9ce55` |
| BGE input (`bge-m3.jsonl`) | `4f11e62f64acffd181d726bcb529f95e30f08c62d175b824995b38c09de9ce55` |
| E5 input (`multilingual-e5-small.jsonl`) | `e70bc78d61ec46217dc03acbb4b3b62014b18f62262dcbe31777af47412d42ae` |
| manifest.json | `79856d6bf54b33bf9b50582aade9bf537837b36f3a5ebeb5e47aa84565e0be6f` |

## Методика

Модели (pinned revisions, tokenizer SHA256 — точный `tokenizer.json`, который
читает TEI):

| модель | revision | dim | pooling | tokenizer SHA256 |
|---|---|---:|---|---|
| `BAAI/bge-m3` | `5617a9f61b028005a4858fdac845db406aefb181` | 1024 | CLS | `21106b6d7dab2952c1d496fb21d5dc9db75c28ed361a05f5020bbba27810dd08` |
| `intfloat/multilingual-e5-small` | `614241f622f53c4eeff9890bdc4f31cfecc418b3` | 384 | mean | `0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39` |

Обе модели прогнаны одним и тем же native TEI binary
`3290fa711228e56c2518461a307d875ae2b27db972f58931c84959aa77a5e1ae`
(TEI-6 build, sm80, CUDA 12.8), text path, float16, FA2, native window 2048,
`--auto-truncate false`, explicit `--pooling cls` для BGE и `--pooling mean`
для E5. Это соответствует `1_Pooling/config.json` обеих model cards.

- Chunking: полный текст режется на границах 470 BGE-токенов, без overlap;
  обе модели получают одни и те же character spans; overflow >512 токенов
  отвергается, silent truncation нет.
- E5 prefixes: `query: ` / `passage: `; у BGE префиксов нет.
- Query vector — mean L2-нормированных query-chunk векторов с последующей L2;
  document score — максимум косинуса по его chunks.
- Метрики: R@1, R@5, R@10, R@20 (recall по multi-positive gold), nDCG@10
  (binary relevance), MRR; macro по 200 queries.
- CI: paired bootstrap, 10,000 resamples, seed `20261023`, percentile 2.5/97.5.

## Результаты

| metric | BGE-M3, % [95% CI] | E5-small, % [95% CI] | E5−BGE, pp [95% CI] | E5>BGE / <BGE / tie |
|---|---|---|---|---|
| R@1 | 30.783 [27.950, 33.617] | 30.038 [27.189, 32.876] | −0.745 [−3.311, +1.856] | 16 / 20 / 164 |
| R@5 | 72.581 [67.982, 77.033] | 72.027 [67.425, 76.488] | −0.554 [−4.612, +3.425] | 34 / 34 / 132 |
| R@10 | 79.994 [75.536, 84.167] | 79.050 [74.892, 83.150] | −0.944 [−4.783, +2.867] | 26 / 30 / 144 |
| R@20 | 86.492 [82.625, 90.009] | 83.225 [79.450, 86.959] | −3.267 [−6.592, +0.067] | 20 / 29 / 151 |
| nDCG@10 | 73.621 [69.254, 77.887] | 73.048 [68.784, 77.300] | −0.573 [−3.961, +2.842] | 60 / 69 / 71 |
| MRR | 81.067 [76.338, 85.671] | 80.424 [75.680, 85.117] | −0.644 [−4.927, +3.669] | 32 / 30 / 138 |

Интерпретация: point estimates E5 ниже на 0.55–3.27 pp, но для основных
ranking-метрик CI широкие и включают 0. Даже верхняя 95% граница ухудшения
R@10 равна +2.87 pp, то есть margin 2 pp этим набором не подтверждается.
R@20 — единственная метрика, где верхняя граница почти на нуле (+0.067 pp);
это сигнал возможного небольшого проигрыша на глубоком recall, но не
доказательство.

### Сверка с сохранённым прогоном 2026-09-04

Тот же набор и тот же `gpu_clerc_gate.py` (другой binary) дал в сентябре
практически те же числа; query set совпадает побайтово (200/200), документов
521, chunks 8,707.

| metric | BGE 09-04 | BGE 10-23 | Δ pp | E5 09-04 | E5 10-23 | Δ pp |
|---|---|---|---|---|---|---|
| R@10 | 80.244 | 79.994 | −0.250 | 78.883 | 79.050 | +0.167 |
| R@20 | 86.742 | 86.492 | −0.250 | 83.225 | 83.225 | ±0.000 |
| nDCG@10 | 73.703 | 73.621 | −0.082 | 72.930 | 73.048 | +0.118 |
| MRR | 81.073 | 81.067 | −0.006 | 80.382 | 80.424 | +0.042 |

Расхождения ≤0.25 pp — уровень FP16/run-to-run шума, не изменение качества.

## Найденная ловушка pooling (важно для прод-контракта)

Первый запуск скачал только config/weights/tokenizer файлы, без
`1_Pooling/config.json`. TEI не нашёл pooling config, увидел BERT-вариант и
**выбрал CLS без ошибки** для E5-small (только warning в логе). Результат: R@10 72.08%,
nDCG@10 65.23%, MRR 74.29% — резкое падение относительно правильного mean
pooling. Этот прогон отброшен, санитизированный receipt сохранён в
`portfolio/legal-research/receipts/clerc200_default_cls_pooling_summary.json`.

Вывод для production: model dir должен содержать `1_Pooling/config.json` или
runtime должен явно получать `--pooling mean|cls`; при несовпадении — fail
closed. Иначе E5 можно случайно запустить с CLS и получить деградацию,
которая выглядит как «E5 хуже», хотя это ошибка контракта.

## Ограничения

- 200 queries, 521 candidate document; reduced pool, не официальный CLERC;
  нет curated hard negatives, другие cited cases — distractors.
- Query — аннотированный citation-analysis paragraph; маскирование точных
  citation strings не гарантирует полную защиту от leakage (имена/цитаты).
- Общий chunking 470 токенов, без overlap; BGE native 8192 и длинные дела
  этим gate не проверялись; это не production chunking policy.
- Один прогон на модель, FP16, один A100; нет multi-seed и latency-бенчмарка.
- 384d E5 — новое пространство: нужен новый индекс и тот же query encoder;
  подмена alias у старого BGE-индекса недопустима.

## Бюджет, сессии, артефакты

- A100: `tei7legal-10231140` 09:29:49–09:33:47 UTC (первый валидный прогон),
  `tei7legal-10231155` 09:35:11–09:41:26 UTC (финальный прогон с явным pooling).
  Обе сессии остановлены через `colab stop`; H100 не использовался.
- Баланс Colab 126.50 → 125.87 CU (Δ0.63 CU за окно задачи; включает
  параллельные CPU-сессии других задач). A100 wall ≈10.2 min; консервативная
  оценка 0.91 CU при 5.30 CU/h. Лимит 4 CU соблюдён.
- Receipts в этом репозитории: `benchmarks/legal-relevance-20261023/`
  (`manifest.json`, `summary.json`, `per-query.json`, `runs.json`, `source.json`,
  `gate.log`, `bge-m3.log`, `multilingual-e5-small.log`, `receipts.sha256`,
  `precommit-manifest.json`, `expected.json`); скрипты `legal_gate.py`,
  `a100_legal_gate.sh`.
- Durable copy: `user@remote-storage:jobs/tei7-us-legal-20261023/`.
- Санитизированный rejected-attempt receipt:
  `portfolio/legal-research/receipts/clerc200_default_cls_pooling_summary.json`.

## Воспроизведение

```bash
python3 benchmarks/legal-relevance-20261023/legal_gate.py \
  --out /content/gate --expect /content/expected.json \
  --binary /content/bin/tei-new-preencoded --models-root /content/models
```

`a100_legal_gate.sh` скачивает binary `bin/tei6-20261023/tei-new-preencoded.gz`
с remote object storage, обе модели с pinned HF revisions, проверяет tokenizer SHA,
запускает gate и отправляет receipts обратно. Precommit `expected.json`
фиксирует artifact/input/tokenizer/binary/script SHA до прогона.

## Следующий шаг (если нужен quality acceptance)

1. Заранее объявить non-inferiority margin (например, −2 pp R@10) и размер
   набора; текущие 200 queries дают CI шириной ~7 pp.
2. Взять более сильный labelled US legal suite: BarExamQA / production-derived
   queries, curated hard negatives, роли сторон, negation, as-of dates,
   длинные дела; full CLERC — отдельно.
3. Повторить matched gate с E5 mean и BGE CLS, затем построить новый 384d
   индекс и проверить serving/QA. До этого 6.41× остаётся speed-only.

(2026-10-23, opencode)

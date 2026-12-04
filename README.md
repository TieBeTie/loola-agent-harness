# Loola agent harness: динамические тулы и сжатие контекста без поломки префиксного кэша

Может ли минимальный кодинг-агент подгружать тулы по требованию и сжимать историю при переполнении окна и при этом брать почти весь промпт из префиксного кэша сервера?

**Да, по устройству; числа ниже** (см. [Результаты](#результаты)).

$$
\underbrace{\mathrm{hist}_{t-1}\ \text{префикс}\ \mathrm{hist}_t}_{\text{попадание в кэш на каждом шаге}}
\quad\text{кроме}\quad
\underbrace{\mathrm{compactions}\ll\mathrm{turns}}_{\text{один пересчёт на сжатие}}
$$

## Критерии

Задание выполнено, если улучшенный харнесс на той же длинной задаче и той же модели сохраняет или повышает успешность и снижает расход, а каждая метрика ниже измерена как `baseline → improved`. Каждая группа проверяет свою часть цели; все метрики пишутся в `logs/run-*.json` ([metrics.py](metrics.py), тесты в [tests/test_metric_units.py](tests/test_metric_units.py)).

| Цель | Метрика | Лучше |
| :--- | :--- | :--- |
| Успешность | `success` (внешний скрипт проверки), `pass^k` (решено во всех k запусках) | ↑ |
| | `turns`, `tool_errors`, `wasted_turns` (повторённые вызовы) | ↓ |
| | `self_fixed` (ошибки, исправленные самой моделью), `harness_caught` (ошибки, перехваченные харнессом) | ↑ / отчёт |
| Расход токенов | `prompt_tok`, `new_tok = prompt_tok − cached_tok`, `out_tok`, `cost_per_success` | ↓ |
| Префиксный кэш | `hit_rate = cached_tok / prompt_tok` | ↑ |
| | `ttft_mean_s` (время до первого токена) | ↓ |
| Подгрузка тулов | `tools_tok_est` (схемы тулов в каждом запросе), `missed_loads`, `unused_loads` | ↓ |
| | `loads` | отчёт |
| Сжатие истории | `peak_ctx` | ≤ окно |
| | `recompute_tok` (пересчитано после сжатия) | ↓ |
| | `recall` (факты, пережившие сжатие) | ↑ |
| | `compactions` | отчёт |
| Задержка | `wall_time_s` | ↓ |

## Контекст

$$
\begin{aligned}
&\mathrm{hist}_0=(\mathrm{sysPrompt},\ \mathrm{task}),&&\text{Рассмотрим агента, история которого начинается с системного промпта и задачи;}\\
&(\mathrm{text}_t,\ \mathrm{calls}_t)=\mathrm{LLM}(\mathrm{hist}_{t-1};\ \mathrm{tools}),&&\text{на шаге } t \text{ модель отвечает текстом или вызовами тулов,}\\
&\mathrm{hist}_t=\mathrm{hist}_{t-1}\,\|\,(\mathrm{callMsg}_t,\ \mathrm{result}_k)_{k\in\mathrm{calls}_t},&&\text{и вызовы с результатами дописываются в конец.}\\
&|\mathrm{sysPrompt}|+|\mathrm{tools}|+|\mathrm{hist}_t|\le\mathrm{window},&&\text{Трудность: история растёт без границы,}\\
&|\mathrm{tools}|\ \text{растёт с числом тулов},&&\text{описание каждого тула оплачивается на каждом шаге,}\\
&\mathrm{hitRate}=\mathrm{cachedTok}/\mathrm{promptTok},&&\text{а любая правка префикса заставляет сервер пересчитать всё после неё.}
\end{aligned}
$$

## Цель

Удержать запуск в окне и описания тулов вне промпта<br>при наибольшей успешности и наименьшем числе пересчитанных токенов.

$$
\begin{aligned}
\max_{\mathrm{cfg}}\quad&\mathrm{success}(\mathrm{cfg})\\
\text{затем}\ \min_{\mathrm{cfg}}\quad&\mathrm{newTok}(\mathrm{cfg})=\mathrm{promptTok}-\mathrm{cachedTok}\\
\text{при}\quad&\mathrm{peakCtx}(\mathrm{cfg})\le\mathrm{window}.
\end{aligned}
$$

# Задача 1

Описать харнесс так, чтобы каждый механизм был одним отображением с фиксированным контрактом, и измерить каждую цель своей метрикой.

| Версия | Тулы в запросе | Сжатие | Ошибки | Запуск |
| :--- | :--- | :--- | :--- | :--- |
| Общая модель | $`\displaystyle \mathrm{tools}:\ \text{неизменны за запуск}`$ | $`\displaystyle \Phi_{\rm compact}:\ \mathrm{hist}\mapsto(\mathrm{sysPrompt},\mathrm{task},\mathrm{summary},\mathrm{tail})`$ | $`\displaystyle \mathrm{error}\mapsto\begin{cases}\text{модели},&\text{она может исправить}\\\text{харнессу},&\text{детерминированно}\end{cases}`$ | |
| [Baseline](agent.py)<br>[baseline-long.json](configs/baseline-long.json) | $`\displaystyle \mathrm{tools}^{(0)}=\{\text{все 12 схем}\}`$ | $`\displaystyle \text{нет: }\mathrm{hist}\ \text{растёт, пока сервер не откажет}`$ | $`\displaystyle \text{все ошибки уходят модели текстом;}\ \text{ошибка HTTP роняет запуск}`$ | `python harness.py --config configs/baseline-long.json` |
| [Improved](harness.py)<br>[improved-long.json](configs/improved-long.json) | $`\displaystyle \begin{aligned}&\mathrm{tools}^{(1)}=\{\mathrm{bash},\ \mathrm{tool\_search},\ \mathrm{use\_tool},\ \mathrm{load\_skill}\}\\&\text{каталог: строка на тул и скилл в }\mathrm{sysPrompt}\\&\text{схемы и скиллы приходят результатами тулов}\end{aligned}`$ | $`\displaystyle \begin{aligned}&\text{порог: }\widehat{\mathrm{prompt}}_t>0.75\cdot\mathrm{window}\\&\mathrm{summary}=\mathrm{LLM}(\mathrm{hist}\,\|\,\text{«сожми»})\ \ \text{(из кэша)}\\&\mathrm{tail}=\text{последние ходы}\le\mathrm{keepRecent},\ \text{разрез по ходу}\\&\text{загруженные схемы повторены в summary}\end{aligned}`$ | $`\displaystyle \begin{aligned}&\text{модели: битый JSON, неверные аргументы + схема,}\\&\quad\text{неизвестный тул + похожие имена, код}\ne0\\&\text{харнессу: повтор HTTP 429/5xx, обрезка вывода,}\\&\quad\text{переполнение окна}\to\Phi_{\rm compact}\end{aligned}`$ | `python harness.py --config configs/improved-long.json` |

Все константы лежат в [config.json](config.json); конфиг запуска в [configs/](configs/) называет его `base` и переопределяет только отличия, а также задачу `run.task`, подготовку `run.setup` и проверку `run.check`.

## Длинная задача

[bench/make_long_task.py](bench/make_long_task.py) создаёт пакет из 8 модулей с ошибками и тестами, всего около 43 тысяч символов кода, больше окна в 16 тысяч токенов. Агент сначала один раз запускает `start.py`, который печатает метку сборки каждого модуля и удаляет себя, затем чинит модули, пока тесты не пройдут, и в конце пишет `REPORT.md` с метками. Метки есть только в истории агента, поэтому их доля в отчёте и есть `recall` после сжатия. Проверка: [bench/check_long_task.py](bench/check_long_task.py) печатает `TESTS a/8` и `RECALL b/8`.

# Результаты

Прогоны `baseline → improved` на длинной задаче идут; таблица появится здесь. Первая короткая проверка на `openai/gpt-4o-mini` через OpenRouter (демо-задача, по одному запуску): описания тулов в запросе $816\to271$ токенов, доля кэша $0.54\to0.70$. Отдельно: на одинаковом префиксе сервер отдал из кэша 1920 из 2039 токенов промпта (`python check_cache.py`).

# Вопросы задания

**1. Как сделать compaction и подгрузку скиллов так, чтобы не инвалидировать Prompt Cache (KV-cache префикса) на каждом шаге?**

**2. Какие ошибки тулов нужно отдавать обратно модели для самоисправления, а какие перехватывать детерминированно на уровне харнесса?**

# Запуск

```
pip install -r requirements.txt
echo LLM_API_KEY=... > .env
python -m pytest -q tests                            # 26 тестов, поддельный сервер, ключ не нужен
python harness.py --config configs/improved-long.json
```

| Файл | Роль |
| :--- | :--- |
| [agent.py](agent.py) | исходный цикл из задания и метрики |
| [harness.py](harness.py) | улучшенный цикл: динамические тулы и скиллы, сжатие, политика ошибок |
| [tools.py](tools.py) | реестр тулов, проверка аргументов, обрезка вывода |
| [llm.py](llm.py) | клиент `/chat/completions`: потоковый ответ (TTFT), повторы |
| [metrics.py](metrics.py) | метрики запуска и сводка по запускам |
| [skills/](skills/) | примеры скиллов, подгружаются по требованию |
| [bench/](bench/) | длинная задача и её проверка |
| [AGENTS.md](AGENTS.md) | заметки для кодинг-агентов; лог сессии в [logs/](logs/) |

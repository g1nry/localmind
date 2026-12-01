# LocalMind на Windows: нативный запуск

Инструкция для Windows x64, PowerShell 5.1 или 7, Python 3.11/3.13. WSL, Bash, Make и Docker для запуска самого приложения не требуются. Команды выполняются из корня клонированного репозитория.

## Что проверяет CI

В CI используются нативные Windows Server 2022 runners с Python 3.11 и 3.13. Проверяются тесты, сборка, установка wheel, файловые операции, CLI и старт HTTP backend. Сценарий `index → search → fetch` использует HTTP-заглушку embeddings, а не настоящую модель.

Настоящие Ollama и PostgreSQL + pgvector на Windows в этом этапе не проверяются. Интеграционные тесты настоящего PostgreSQL остаются на Linux. Установка бинарного Psycopg на Windows проверяется, но сама по себе не доказывает работу конкретного Windows-сервера БД. Поддержка ARM64 и обучение моделей здесь не заявляются.

## 1. Окружение Python

Установите 64-разрядный CPython 3.13 либо 3.11 и Git for Windows. Для примеров ниже выбран Python 3.13; при использовании 3.11 замените аргумент `-3.13` на `-3.11`.

```powershell
py -3.13 --version
py -3.13 -m venv .venv
$Python = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $Python -m pip install --upgrade pip
& $Python -m pip install -e ".[postgres]"
$LocalMind = (Resolve-Path .\.venv\Scripts\localmind.exe).Path
& $LocalMind --help
```

Проверяйте `$LASTEXITCODE` после команды; при ненулевом значении устраните ошибку до следующего шага. Если PostgreSQL не нужен, достаточно `pip install -e .`; extra `postgres` устанавливает драйвер и пул соединений, а не сервер PostgreSQL или расширение pgvector.

Активация окружения не обязательна. Вызов по полному пути избавляет от необходимости менять PowerShell ExecutionPolicy ради `Activate.ps1`. Переменные `$Python` и `$LocalMind` нужны только в текущем окне PowerShell; в новом окне задайте их заново.

Если `py` отсутствует, используйте полный путь к установленному `python.exe` для создания venv. После этого остальные команды работают через `$Python`.

## 2. UTF-8 и локальная конфигурация

CLI выдаёт UTF-8 в stdout и stderr. Для корректного декодирования в том числе в старом Windows PowerShell задайте кодировку текущего терминала:

```powershell
$Utf8 = [System.Text.UTF8Encoding]::new($false)
[Console]::OutputEncoding = $Utf8
$OutputEncoding = $Utf8
```

Сначала настроим JSON-backend: он позволяет проверить LocalMind без установки PostgreSQL. Документы разместим вне Git-репозитория.

```powershell
$KnowledgeDir = Join-Path $env:USERPROFILE 'LocalMindKnowledge'
New-Item -ItemType Directory -Force -Path $KnowledgeDir | Out-Null
$KnowledgeToml = ConvertTo-Json -Compress -InputObject ($KnowledgeDir.Replace('\', '/'))
$ConfigPath = Join-Path (Get-Location).Path 'config.windows.local.toml'
$ConfigText = @"
[app]
host = "127.0.0.1"
port = 8000

[ollama]
base_url = "http://localhost:11434"
chat_model = "qwen2.5:7b"
embedding_model = "nomic-embed-text"
timeout = 120.0

[data]
dir = "./data"

[storage]
backend = "json"
dsn_env = "LOCALMIND_DATABASE_URL"
index_name = "windows-local"
embedding_dimensions = 768
embedding_revision = "v1"

[sources.docs]
root = $KnowledgeToml
exclude = ["private/**", "**/drafts/**"]
"@
[System.IO.File]::WriteAllText($ConfigPath, $ConfigText, $Utf8)
$env:RAG_AGENT_CONFIG = $ConfigPath
```

`config.windows.local.toml` исключён из Git. В нём могут быть личные пути, но пароли туда добавлять не нужно. Данные в `./data` также уже исключены из Git. Не коммитьте пользовательские документы и модели.

Если редактируете TOML вручную, используйте `root = 'C:\Users\Name\Knowledge'` либо `root = "C:/Users/Name/Knowledge"`. Обычная строка `"C:\Users\..."` обрабатывает обратные слеши как escape-последовательности и может оказаться невалидной. Относительные пути в TOML вычисляются от файла конфигурации, не от текущего каталога терминала.

Файл конфигурации должен быть UTF-8 без BOM. В Windows PowerShell 5.1 `>` и `Out-File` по умолчанию могут записать UTF-16, а `Set-Content -Encoding UTF8` — добавить BOM. Поэтому пример использует `WriteAllText` с явным `UTF8Encoding(false)`.

Переменная `RAG_AGENT_CONFIG`, как и другие `$env:...` в этой инструкции, действует в текущем процессе PowerShell и его дочерних процессах. В другом терминале задайте её заново. Переменные окружения настроек имеют приоритет над TOML; проверьте, что старые `DATA_DIR`, `INDEX_PATH` и `LOCALMIND_STORAGE_BACKEND` не указывают на другую базу.

## 3. Подключение нативной Ollama

Установите [Ollama для Windows](https://docs.ollama.com/windows). После установки она обычно работает в фоне и предоставляет API на `http://localhost:11434`.

```powershell
ollama pull nomic-embed-text
ollama pull qwen2.5:7b
Invoke-RestMethod -Uri 'http://localhost:11434/api/tags'
```

Для `index` и `search` нужна embedding-модель `nomic-embed-text`. Модель Qwen нужна для чата. Если Ollama уже работает в фоне, второй `ollama serve` на том же порту запускать не нужно. Наличие модели и достаточность RAM/VRAM зависят от выбранного оборудования; Windows CI не измеряет скорость и требования реальных моделей.

## 4. Индексация, поиск и чтение

Создайте тестовый Markdown-файл в `$KnowledgeDir` через редактор с сохранением в UTF-8 либо выполните:

```powershell
$Example = Join-Path $KnowledgeDir 'localmind-example.md'
if (-not (Test-Path $Example)) {
    [System.IO.File]::WriteAllText($Example, "# LocalMind`nЭто тестовая заметка о локальной базе знаний.", $Utf8)
}
& $LocalMind index --source docs --dry-run
& $LocalMind index --source docs
& $LocalMind search 'локальная база знаний' --source docs
$SearchJson = & $LocalMind search 'локальная база знаний' --source docs --json
if ($LASTEXITCODE -ne 0) { throw 'Поиск завершился с ошибкой.' }
$SearchResult = ($SearchJson -join "`n") | ConvertFrom-Json
if ($SearchResult.contexts.Count -eq 0) { throw 'Совпадений нет: проверьте документы и запрос.' }
$Hit = $SearchResult.contexts[0]
& $LocalMind fetch $Hit.chunk_id --version $Hit.version
```

`fetch` читает снимок из индекса и не требует запущенной Ollama. `index` и `search` не запускают chat-модель. Коды завершения: `0` — успех, `1` — ошибка выполнения или частичная ошибка индексации, `2` — неверные аргументы. Диагностика идёт в stderr; `--json` выдаёт результат в stdout.

Для сохранения JSON без изменения кодировки PowerShell:

```powershell
$ReportPath = Join-Path (Get-Location).Path 'data\search-result.json'
[System.IO.File]::WriteAllText($ReportPath, ($SearchJson -join "`n"), $Utf8)
```

Результат `search` — отчёт, а не файл векторного индекса для `db import-json`.

## 5. HTTP backend

```powershell
& $LocalMind
```

В другом окне PowerShell:

```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health'
$Body = @{ message = 'Что известно о локальной базе знаний?' } | ConvertTo-Json
Invoke-RestMethod -Uri 'http://127.0.0.1:8000/api/agent/chat' -Method Post `
    -ContentType 'application/json; charset=utf-8' -Body ([System.Text.Encoding]::UTF8.GetBytes($Body))
```

Вызов чата требует доступной модели Qwen из конфигурации. До первого чата `/health` показывает `agent_initialized: false`: это ожидаемая ленивая инициализация. Остановка сервера — `Ctrl+C`.

## 6. PostgreSQL + pgvector без WSL и Docker

Этот раздел — инструкция ручной установки, а не отчёт о пройденном Windows-интеграционном тесте. Для JSON-backend его можно пропустить. Если уже есть совместимая нативная БД, достаточно настроить подключение и выполнить `localmind db migrate`.

### Установка сервера и расширения

1. Установите [PostgreSQL 17 для Windows](https://www.postgresql.org/download/windows/), включая Command Line Tools. Запомните пароль администратора `postgres`.
2. Установите C++ Build Tools для Visual Studio 2022.
3. Соберите pgvector под установленный PostgreSQL согласно [инструкции pgvector](https://github.com/pgvector/pgvector#windows). Ниже версия 0.8.2, совпадающая с Linux CI проекта.

Следующий блок выполняется **в x64 Native Tools Command Prompt for VS 2022 с правами администратора**. Это штатный Windows CMD с настроенным компилятором, не PowerShell и не WSL:

```bat
set "PGROOT=C:\Program Files\PostgreSQL\17"
cd /d "%TEMP%"
git clone --branch v0.8.2 --depth 1 https://github.com/pgvector/pgvector.git pgvector-localmind-v0.8.2
cd pgvector-localmind-v0.8.2
nmake /F Makefile.win
nmake /F Makefile.win install
```

При другом каталоге установки исправьте `PGROOT`. Если каталог исходников уже существует, используйте новую пустую папку. Версия PostgreSQL и архитектура сборки расширения должны совпадать с сервером; не копируйте DLL от другого major PostgreSQL.

### Создание БД и роли из PowerShell

Вернитесь в обычное окно PowerShell из предыдущих шагов:

```powershell
$Psql = 'C:\Program Files\PostgreSQL\17\bin\psql.exe'
& $Psql -h 127.0.0.1 -U postgres -d postgres -c 'CREATE ROLE localmind LOGIN;'
& $Psql -h 127.0.0.1 -U postgres -d postgres -c '\password localmind'
& $Psql -h 127.0.0.1 -U postgres -d postgres -c 'CREATE DATABASE localmind OWNER localmind;'
& $Psql -h 127.0.0.1 -U postgres -d localmind -c 'CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;'
```

Команды создания роли и БД предназначены для первого запуска и не являются повторяемыми миграциями. Если роль или БД уже существуют, используйте существующие настройки. `\password` запрашивает пароль интерактивно; не указывайте настоящий пароль в исходниках или в командной строке. Проверяйте `$LASTEXITCODE` после каждой команды.

### Настройка LocalMind

В `config.windows.local.toml` измените только `storage.backend` на `"postgres"`. Проверьте `embedding_dimensions`: значение должно соответствовать выбранной embedding-модели.

```powershell
$Credential = Get-Credential -UserName localmind -Message 'Пароль роли PostgreSQL localmind'
$env:PGPASSWORD = $Credential.GetNetworkCredential().Password
$env:LOCALMIND_DATABASE_URL = 'host=127.0.0.1 port=5432 dbname=localmind user=localmind'
& $LocalMind db migrate
& $LocalMind index --source docs --dry-run
& $LocalMind index --source docs
& $LocalMind search 'локальная база знаний' --source docs --json
```

`PGPASSWORD` используется libpq вместе с DSN; DSN не содержит сам пароль. Переменные доступны дочерним процессам текущего терминала. Не сохраняйте их в Git. После завершения работы можно удалить их:

```powershell
Remove-Item Env:PGPASSWORD, Env:LOCALMIND_DATABASE_URL -ErrorAction SilentlyContinue
$Credential = $null
```

JSON-файл не переносится автоматически при переключении backend. Проще заново индексировать исходники; при необходимости см. `db import-json` в основном README. Ревизия, модель и размерность закреплены за именем PostgreSQL-индекса. Для другой модели выберите новый `index_name`.

## 7. Особенности Windows

- Источники и отчёты поддерживают пробелы и кириллицу; относительные пути в отчётах используют `/`.
- Исключения на Windows не учитывают регистр и принимают `\` или `/` в масках. На Linux сохраняется чувствительность к регистру.
- Символические ссылки и junction внутри источника пропускаются, включая junction, указывающий обратно на корень.
- Для создания symlink в тестах могут потребоваться Developer Mode или дополнительные права. Тест сообщает о пропуске, если создать symlink нельзя; это не отключает остальные файловые проверки. Junction проверяется отдельным Windows-тестом.
- Чтение исходников выполняется в бинарном режиме: CRLF и Ctrl+Z не меняют содержимое. Документы по-прежнему должны быть UTF-8; Windows-1251 автоматически не перекодируется.
- Идентичность источника связана с абсолютным путём на машине. Перенос базы с Linux на Windows или перенос корня создаёт другой источник; прозрачной перепривязки и синхронизации удалений пока нет.
- Для JSON используйте один процесс записи. Изменяемый файл индекса нельзя держать открытым в программе, которая блокирует его замену.

## 8. Самостоятельная проверка

```powershell
& $Python -m pip install -e ".[dev,postgres]"
& $Python -m pytest -ra
& $Python -m build
```

Без `LOCALMIND_TEST_DATABASE_URL` восемь интеграционных тестов PostgreSQL пропускаются. Для них нужна отдельная тестовая БД с установленным pgvector и достаточными правами для миграций. Они не должны запускаться на рабочей БД с пользовательскими данными.

Проверки установленного wheel в CI выполняются после удаления editable-установки. Они запускают CLI из временного каталога, используют пути с кириллицей и пробелами и подтверждают чтение сохранённого фрагмента при остановленном HTTP-провайдере и удалённом исходнике.

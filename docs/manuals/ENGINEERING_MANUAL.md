# AI 檢測系統工程維運手冊

文件對象：設備、製程、AI、軟體與 IT 工程人員
適用範圍：`yolo11_inference`、與其連接的 `Yolo11_auto_train`
文件擁有者：AI／設備工程
最後核對：2026-12-18（2.2.1，main `43c866e`）

日常檢測與班組長複核操作請先看
[操作者手冊](OPERATOR_MANUAL.md)。本手冊是工程交接主入口；專題細節仍以
文末連結的單一主題文件為準。

## 1. 系統邊界

系統採本機優先設計：

```text
相機／保存影像
    -> yolo11_inference
    -> 判定、證據影像、SQLite
    -> 人工複核
    -> 檔案式 handoff
    -> Yolo11_auto_train
    -> 資料 Gate、YOLO Gate、Position Gate
    -> 版本化權重／設定
    -> yolo11_inference 安全重載

SQLite outbox
    -> 公司 HTTPS API（選配、背景、可離線）
```

關鍵原則：

- 檢測先寫入本機，網路中斷不阻擋產線。
- 權重、設定、位置報告與部署 manifest 是同一版本單位。
- 新模型未通過 Gate 時保留目前產線版本。
- GUI 背景工作透過 Qt signal/slot 回到 UI thread。
- 資料庫短交易內只做狀態更新；HTTP 與大型 I/O 不在交易鎖內執行。

架構細節見 [模組架構](../architecture/MODULE_ARCHITECTURE.md)。

## 2. 目錄與資料責任

| 路徑 | 用途 | 備份／版本策略 |
| --- | --- | --- |
| `config.yaml` | 站點全域設定 | 隨 release 保存 |
| `config.local.yaml` | 本機覆寫；不進版控 | 站點加密備份 |
| `models/<產品>/<工位>/<類型>/` | 權重、模型設定、位置與顏色設定 | 版本化、保留 checksum |
| `Result/` | 檢測影像、JSON、報表與 SQLite | 依保存政策備份 |
| `Result/inspection_records.sqlite3` | 可查詢檢測、複核與同步索引 | 線上 SQLite 備份 |
| `Result/database_backups/` | 已驗證的資料庫備份 | 另存公司備份位置 |
| `../Yolo11_auto_train/data/` | 補訓資料與 handoff | 不可任意清理 |
| `../Yolo11_auto_train/runs/` | 訓練、驗證與報告 | 依模型 release 保存 |
| `dist/yolo11_inference/` | 完整 Windows 部署包 | 整個資料夾為 release |

影像檔保留在檔案系統，SQLite 只保存可查詢 metadata 與路徑，不把大圖 BLOB
塞進資料庫。

## 3. 設定載入與變更控制

設定優先順序由低至高：

1. 根目錄 `config.yaml`；
2. 同層 `config.local.yaml` 的站點覆寫；
3. `models/<product>/<area>/<type>/config.yaml` 的模型覆寫。

模型設定只套用到該次切換產生的私有設定副本，不直接修改共享全域設定。
新引擎初始化成功後才原子切換；初始化失敗時舊引擎仍可用。

產品有生效中的檢測組合（發版）時，第 3 層改由發版鎖定的設定快照取代，
只有站點欄位（曝光、增益、光源、開線校正目標、存檔開關、輸出路徑等）
仍取自模型 `config.yaml`。所以有發版時，直接改模型 `config.yaml` 的規則
欄位不會生效；要改規則請用第 5.1 節的`編輯目前檢測參數`，它會建立候選組合。

模型設定裡哪些欄位會被執行期採用，以 `core/model_config_fields.py` 為準：
寫在模型設定裡的 `width`、`height`、`machine_id` 等站點全域欄位不會生效，
`timeout` 只有融合模式（已停用）使用。

### 3.1 應放在哪個設定檔

| 設定 | 建議位置 |
| --- | --- |
| 公司同步、備份週期、Result 根目錄 | 全域 `config.yaml` |
| 機台名稱、工單、相機序號、本機輸出路徑 | `config.local.yaml` |
| 權重、conf、IoU、imgsz、expected_items | 模型 `config.yaml` |
| 位置 expected boxes／容差 | 模型設定或同模型的 `position_config.yaml` |
| 顏色規則／門檻 | 模型 `config.yaml`／`color_stats.json` |
| Token、密碼、私鑰 | Windows 環境或公司 Secret 管理；禁止寫 YAML |

修改流程：

1. 停止檢測。
2. 備份目前設定與模型版本。
3. 只修改核准範圍。
4. 執行 YAML、路徑與 readiness 驗證。
5. 用 Golden OK 與已知 NG 測試。
6. 記錄修改人、原因、差異與回滾版本。
7. 由 GUI `檢視 > 重新載入模型`或重啟程式啟用。

## 4. 首次部署

### 4.1 接收或建立 release

開發機執行：

```powershell
$env:CI = "1"
$env:YOLO11_PYTHON = "D:\miniconda\envs\yolo_infer_py311\python.exe"
.\build_exe.bat
```

必須部署整個：

```text
dist\yolo11_inference\
```

不可只部署 `yolo11_inference.exe`。完整程序見
[Windows 部署 SOP](../operations/WINDOWS_DEPLOYMENT_SOP.md)。

### 4.2 封裝與相機預檢

在部署資料夾執行：

```powershell
.\yolo11_inference.exe --check-hikrobot-runtime
.\yolo11_inference.exe --check-camera-grab
```

第一個命令驗證隨附 Runtime；第二個命令需要相機未被其他程式占用。
失敗時依 [相機診斷](../operations/CAMERA_RUNTIME_DIAGNOSTICS.md)處理。

### 4.3 資料與恢復預檢

先產生至少一筆已保存檢測，再執行：

```powershell
python -m tools.production_preflight `
  --config config.yaml `
  --backup-restore-drill
```

若該站已要求公司同步，使用 `--strict`，所有檢查必須 PASS：

```powershell
python -m tools.production_preflight `
  --config config.yaml `
  --backup-restore-drill `
  --strict
```

若公司同步尚不在本次 rollout 範圍，`company_sync_configuration` 會是 WARN。
可進行有書面接受的監督式試產，但不可宣稱公司端資料鏈已完成。

## 5. 工程控制台

從主畫面頂端列按`工程控制台`並輸入 PIN：

- 首次使用預設 PIN 時，系統要求立即更換。
- 連續 5 次錯誤會鎖定約 30 秒。
- PIN 狀態跨視窗／程序序列化，儲存失敗時採 fail-closed。
- 離開控制台就會重新鎖定：按`← 返回檢測並鎖定`，或在`模型補訓`頁按
  `開啟資料複核`、`查看詳細進度`（兩者在主視窗另開頁面）都算離開；回到控制台
  必須再輸入一次 PIN。

控制台左側依序有五頁：`版本與上線`、`模型補訓`、`新模型`、`設備與系統`、
`一般與安全`，分述於 5.1–5.5 節。開線校正不在控制台內，見第 5.6 節。

### 5.1 版本與上線

此頁上方顯示`目前正式組合`，下方分成`1 模型與顏色版本`、`2 候選組合`、
`3 組合驗收`、`4 上線與回退`四步，統一管理檢測組合：

- 元件可包含 YOLO、Anomalib、完整顏色基準與顏色方案；
- 候選組合可自由選擇 Pipeline Template 允許的元件，不直接影響產線；
- 組合驗收使用獨立且已人工確認的驗收照片；選取 DRAFT 後可直接鎖定該版
  模型、config、完整顏色基準與逐色修訂，只驗收一個精確組合；
- 驗收完成會對原版本新增不可變驗收證明並顯示為 TESTED，不另建新版本；
- 上線與回滾以完整組合為原子單位，不個別切換 YOLO 或顏色檔；
- 有驗證警告的候選只能限定試用或具名接受風險，`BLOCKED`不得啟用。

五色基準重建、YOLO × 顏色矩陣、指標與啟用規則見
[模型組合驗收與發布](../model_lifecycle/MODEL_COMBINATION_ACCEPTANCE.md)；
切換與回滾的工程步驟見第 10 節。

#### 編輯目前檢測參數

第 1 步的`編輯目前檢測參數`開啟目前產品／工位的模型設定，需先停止檢測。
畫面顯示的是產線實際在跑的值，存檔方式依產品有沒有生效中的組合而不同：

- **沒有生效組合**：存檔寫入模型 `config.yaml`（先建備份），下一次檢測使用新值。
- **有生效組合**：畫面上方寫明產線使用的組合版本，`設定來源`列出組合 ID
  與站點設定檔。
  - `結果與證據保存`（存檔開關、輸出資料夾）是站點設定，存檔後立即生效。
  - 其他規則參數（conf、IoU、數量嚴格、跨類別重複框、位置、顏色開關、
    非預期類別、應檢元件等）存檔後會建立一個 DRAFT 候選組合：和目前組合
    只差 YOLO 設定，新的設定快照存在
    `models/<product>/<area>/yolo/versions/params/`。產線維持原組合，直到這個
    候選完成組合驗收並在`4 上線與回退`啟用；回退時參數也一起回到舊值。
  - 每次修改都以目前產線的組合為底，不會疊加其他尚未上線的候選；
    同樣的修改再存一次，會沿用已建立的候選。
  - 模型權重、顏色模型、顏色檢查器與輸入尺寸跟著組合的元件走，這裡不能改；
    要換請走模型補訓或候選組合。
  - Anomalib 類型有生效組合時，這裡只能查看。
- 只改 conf 或 IoU 的組合上線後，開線檢查的 Golden 基準身分包含這兩個值，
  可能要求重建基準。

推論逾時不在這個畫面：YOLO 路徑不使用它（只有已停用的融合模式讀取）。

模型設定中的兩個 IoU 用途不同：

- `YOLO NMS IoU（同類框）`是模型原本的分類別 NMS 門檻；
- `跨類別重疊 IoU`只用於顏色複核後的保守重複框處理。

`跨類別重複框`可選`僅觀察`或`消除`。自動消除必須同時通過高 IoU、
中心距離、面積相似度、不同 YOLO 原類別、相同 verified class 與兩筆顏色
PASS。位置檢測啟用時，首版會 fail-closed 顯示
`blocked_position_enabled`，不會消除框。不要以降低門檻或關閉 strict count
取代此規則。

歷史資料唯讀重播：

```powershell
python tools/audit_cross_class_duplicates.py ..\Result\20260729\Cable1\A `
  --config models\Cable1\A\yolo\config.yaml `
  --output-json ..\release_artifacts\yolo11_inference\duplicate_audit_Cable1_A.json
```

`--config` 將 replay 綁定到實際 duplicate policy；evidence 輸出必須在掃描的
`Result` 樹外。snapshot/config/結構錯誤或 runtime 不可執行的 policy 會回傳非零。
需要 stdout 程式讀取時再加`--json`。停用或回滾時，在模型設定取消啟用；Pipeline 會
同步移除`cross_class_duplicate_filter`，已保存的 raw detections 不受影響。
Cable1/A 1.0.6 的現行設定保留相同門檻，但 production checkout 固定為
`report_only`。歷史版本快照若仍為 `suppress`，未完成 500 次、完整班次與
具名批准前不得切換啟用。

### 5.2 模型補訓

`模型補訓`頁用五個步驟顯示目前產品／工位最新一個批次走到哪裡，每一步寫出
實際狀態；卡住時寫出原因：

| 步驟 | 顯示什麼 | 從這裡做什麼 |
| --- | --- | --- |
| 1 挑選 NG | 批次編輯中或已送出幾張 | `開啟資料複核`：建立批次、選圖、複核與送訓 |
| 2 標註 | 還有幾張待補框；資料不足時寫出訓練程式回報的原因 | 補框在訓練程式開啟的 LabelImg 完成 |
| 3 訓練與關卡 | 進度；部署成功後列出六道關卡，驗收集的漏檢／過殺與現行模型並排 | `查看詳細進度`：續訓、安全停止、清除紀錄 |
| 4 驗收候選發版 | 部署了但產線還沒用時，系統自動建立的草稿發版，與產線版本逐元件比較 | `快速驗收` |
| 5 上線 | 三種上線方式與不可選的原因 | 填操作人、理由後`上線` |

- 第 4 步的草稿只換 YOLO 模型，顏色等其他元件沿用產線使用中的發版；同一份權重
  只會建立一次。沒有生效中發版的產品不需要這一步：部署後下一次檢測即使用新模型。
- 失敗的關卡只留下訓練程式的錯誤文字，第 3 步會原文顯示；數值要到訓練程式的
  紀錄查。門檻寫在訓練程式裡，部署清單沒有記錄。
- `其他工具 → 訓練工具`保留給工程師做新產品或進階訓練，不在日常補訓路徑上。
  按下後約 10 秒才會出現視窗，這段時間按鈕顯示`開啟中…約 10 秒`，檢測畫面可以照常操作。
  開好後按鈕顯示`訓練工具（已開啟）`，再按會把視窗帶到最前面。開不起來時會跳出視窗寫明原因。
  訓練專案是 0.9.0 或更早的版本時，按鈕無法得知視窗已開，60 秒後恢復；這時再按會多開一個。

同一產品／工位的批次資料夾不可重複。系統預設增加修訂版號；若需升次版或
主版，必須在開始選圖前建立正確名稱，不得用新內容覆寫已存在的資料夾。

### 5.3 新模型

用自己選的圖片從頭訓練一個模型（從通用的 `yolo11n.pt` 開始，不沿用目前的模型）。
和補訓不同：補訓是接著目前模型、用檢測結果複核後的資料；新模型用電腦上挑選的圖片，
或在工位用相機拍的照片。

1. **產品與類別**：選`現有產品`時類別從目前部署的模型讀出，順序不可改（類別編號、
   預期項目與新舊模型比較都靠它）；讀不到時依原模型順序手動填。選`新產品`則填產品、
   工位與類別（逗號分隔，順序即類別編號）。
2. **圖片**：`選擇圖片…`可多選；同一張圖選兩次只保留一份。也可以按`用相機拍…`
   直接用工位相機拍（見下方「用相機拍」）。圖片最好來自不同的板子：系統會把同一張圖的
   增強圖放在同一組，但分不出兩張圖是不是同一片板子，同一片的很多張圖會讓報告分數比上線後
   實際的好（頁面上也有這句提示）。
3. **標註**：`開始標註`會開 LabelImg（透過訓練專案的啟動程式，
   `open_operator_training.bat --label`），類別已預先帶入。用 YOLO 格式存檔；
   沒有物件的圖片也要存檔（空白標註）。關閉 LabelImg 後自動重新計算；未標註的圖片
   不會納入訓練。在 LabelImg 裡新增的類別會顯示為「類別編號不在清單內」，需改正。
4. **訓練**：至少需要 20 張已標註圖片（訓練、驗證、測試至少要分到 3／5／10 張）。
   送出後在背景訓練，進度也會出現在`模型補訓`與`模型更新進度`。訓練次數預設 50；
   沒有 GPU 的電腦每個 epoch 要幾分鐘（2026-12-01 實測 46 張圖約 4.5 分鐘），
   訓練中頁面會依本次的速度顯示預估剩餘時間。同一時間只能有一個新模型在訓練。
5. **中斷與重試**：訓練程序中途結束時，頁面顯示`訓練未完成`與`重新開始訓練`，
   重試會從上次的檢查點接著訓練。訓練程序的輸出記在工作資料夾的 `worker.log`。
6. **同意部署**（2.3.0／訓練 0.7.0 起）：訓練與評估完成後**不會自動部署**。評估關卡通過時，
   工作停在`等待同意部署`，頁面列出：可以部署、各指標與門檻、最弱的類別（recall 最低）、
   評估的權重與指紋（sha256 前 12 碼）。`查看完整報告`開出訓練報告（含「部署判斷」與各類別表）。
   - `同意部署（需 PIN）`：記下同意的是哪一份權重，再啟動一次訓練程序，**只部署那一份**，
     不重新訓練。權重在評估後被改過，或同意的不是同一份，就不部署並標成失敗、寫明原因。
     同意後頁面顯示`正在啟動部署`，接著和以前一樣顯示部署結果。
   - `不部署`：什麼都不會改變，工作顯示`不部署`。之後要部署，得重新送出訓練。
   - 關卡沒過時照舊顯示`訓練未完成`與原因，沒有可以同意的東西。
   - 等待同意時沒有程序在跑，可以隔天再決定；期間別的工作訓練同一產品也不會影響這份候選。

#### 用相機拍

在第 2 步按`用相機拍…`，開啟即時畫面。先放一片板子，按`自動調整曝光`把亮度調到目標，
調好才能拍；之後放一片、按`拍照`（或空白鍵）、換下一片再拍。只拍照、不檢測：不寫入
Result、檢測紀錄與當班統計。

- **先填好第 1 步**：產品名稱或類別不合格時，會在開相機前就擋下，不會拍完才被拒絕。
- **目標亮度**：照片要用這個產品上線後檢測的亮度拍。開線校正每次都會把曝光調到產品的
  目標亮度（整張畫面的平均亮度），所以拍照也先調到同一個目標：
  - 新產品預設 46 ± 1（和 Cable1/A 相同，是本站唯一驗證過的目標），拍第一張前可以改。
  - 現有產品沿用它設定檔裡的開線目標；同一個草稿之前用相機拍過，就沿用那次的目標。
    這兩種情況不能改。
  - 調整用的是開線校正同一套調光邏輯；調好後整批照片用同一個曝光，和開線後整班用同一個
    曝光一樣。改了目標就要重新調整。調不到時（例如曝光到上限仍太暗）會顯示原因。
- **上線後**：新產品部署完成後，新模型頁會把拍照時的目標亮度、曝光與增益寫入這個產品的
  `config.yaml`（只寫入還沒有目標亮度的設定檔），第一次開線就直接調到同一個亮度，不會被
  「未設目標亮度」擋下。需在工程控制台內才會寫入；寫入後頁面會顯示。之後補訓部署會保留
  這些現場欄位。現有產品的設定檔不會被改。
- **亮度提示**：到頂的畫素超過 8% 顯示「過曝」，平均亮度低於 20 顯示「太暗」
  （產線正常的 Cable1/A 原圖約 2%、46）。只提示、不擋拍；出現時先換板子或調整目標。
- **最好一片板子拍一張**：同一片拍很多張，模型只記得那幾片，報告的分數也會比上線後實際的好。
  板子不夠時，同一片要拿起來重新放再拍，不要原地連拍；重放只是比原地連拍好，不等於換一片板子。
  至少要 20 張標註好的照片。這段提示在視窗裡是拍照按鈕上方的藍色框。
- **存放**：照片除了加入這個工作，原檔另存在
  `station_data/captures/<產品>/<工位>/<日期>/`，每張旁邊有同名 `.json`，記錄拍攝時間、
  目標亮度、曝光、增益、亮度與檔案雜湊（工作裡的檔名 `<產品>_<工位>_<雜湊前 16 碼>` 就是
  這個雜湊）。
  刪掉草稿不會刪掉這些原檔。
- **關閉視窗後**：相機改回開窗前的曝光與增益，下一次檢測拿到的第一張就是正確曝光。
  檢測進行中不能開這個視窗。

訓練程式對新模型的關卡：

| 項目 | 新產品 | 現有產品重新訓練 |
| --- | --- | --- |
| 評估門檻（Precision／Recall／mAP） | 適用 | 適用 |
| 必須不輸目前模型 | 無目前模型，不比較 | 適用（在本次測試圖片上比較） |
| 驗收資料集 | 沒有就不檢查 | 有就必須通過 |
| 位置檢測 | 不適用 | 站點已啟用位置檢測時拒絕送訓，請改用補訓 |

同意部署後：現有產品和補訓一樣，到`模型補訓`驗收並上線，驗收前產線仍用目前的模型。
新產品沒有生效中的發版，部署即寫入 `config.yaml`；重新載入模型後就能在頂端選到。
新產品第一次部署的設定只做**數量檢查**：預期項目由這批標註推算（每個類別取各張圖最常見
的數量），線序與顏色檢查預設關閉（顏色基準必須在站上量測，不能用訓練資料的統計）。
正式投產前仍要照第 6 節補齊線序、顏色等設定並驗收。
同意部署後，新模型頁也會在這個產品的設定寫入「位置檢測關閉」（檢測 2.4.0 起），每個新產品都寫，
不論是不是用相機拍的；之後才能用預設的「只訓練 YOLO」模式補訓。和寫入目標亮度一樣，要在工程控制台內
才會寫，已有位置設定的不會被改。寫入失敗時頁面會顯示原因，補訓前請在工程頁關閉位置檢測。

目前不能增加類別：現有產品的新模型類別欄是鎖住的，補訓也沿用站上模型的類別。產品多了新零件，
要另外訓練新模型並調整數量與線序。

資料位置：`<訓練資料>/new_models/<工作編號>/`，與 `data/<產品>/<工位>` 的補訓資料分開，
新模型只學它自己的圖片。

### 5.4 設備與系統

此頁有`相機`、`顯示與輸出`與`自動觸發校正`三區。

#### 相機

- `使用相機`；
- `重新連接`、`斷開連線`；
- `選擇影像...`：選擇保存影像進行單張工程測試，與主畫面的圖片模式相同。

相機、產品、模型或設定變更前先停止檢測。

主畫面頂端列會常駐顯示相機生命週期狀態：

- 黃色代表初始化或重新連線進行中；
- 藍色`相機已連線`只代表 SDK／裝置連線成功，尚未證明取像正常；
- 綠色`相機就緒`必須在 GUI 收到第一張有效影像後才會顯示；
- 紅色代表初始化失敗或執行中失聯，可在停止檢測後直接按狀態旁的
  `重新連接`；
- 灰色代表手動中斷或圖片模式。

相機離線時只停用相機必要的`自動模式`，不全域鎖住單張圖片流程。
若 GUI 顯示已連線但長時間無法進入就緒，先確認沒有其他程式占用相機，
再依[相機診斷](../operations/CAMERA_RUNTIME_DIAGNOSTICS.md)執行硬體擷取預檢。

**圖片模式（沒有相機）**：`使用相機`未勾選時（相機未連線時系統會自動取消勾選），
主畫面的`開始檢測`變成`選擇圖片並檢測`，不必進工程控制台：

- 可一次選多張，選好即檢測第一張；之後按鈕顯示`檢測下一張（2 / 12）`，
  按它或 Space 檢測下一張；
- 按鈕上方的小列顯示目前圖片，`◀`／`▶`檢測前一張／下一張，`選擇圖片…`換另一批；
- 把圖片或整個資料夾拖進視窗也會依序檢測；
- 圖片檢測不受開線校正限制。

#### 顯示與輸出

- `輸出`：目前的檢測結果輸出目錄；
- `顯示檢測框`、`顯示資訊面板`（是否在存檔的標註圖上畫出文字摘要）、
  `顯示原始分頁`、`顯示處理後分頁`。

#### 自動觸發校正

1. 選好產品與工位。
2. 連接相機並啟動自動模式預覽。
3. 治具清空後按`取樣空框`。
4. 放入標準產品後按`取樣產品`。
5. 確認畫面目標仍是同一產品／工位。
6. 檢查系統計算的中間閾值。
7. 按`套用閾值`。
8. 重啟循環並以空框、正常品與移除動作驗證。

更換產品／工位後先前取樣會失效。校正只處理產品有無的觸發閾值，不等於
模型精度或位置 Golden Set 校正。

### 5.5 一般與安全

- `一般設定`：`語言`與`模型`（檢測類型；產品／工位同時有 YOLO 與 Anomalib
  模型時多一個 `fusion`）。操作者畫面不提供語言；模型類型也能在頂端列的`模型`
  選單選（2.1.1 起；2.1.0 曾把模型併進產品選單、每種一筆）。`產品`選單每個產品／
  工位只有一筆，`模型`選單列出它有的類型，YOLO 排第一；只有一種時顯示但不能點開。
  在頂端列換產品，模型一律回到第一種（YOLO），不沿用前一個產品的選擇。兩處同步，
  改哪一邊都一樣。
- `安全性`：`變更 PIN...`。

### 5.6 開線校正

開線校正不在工程控制台內，而是主畫面頂端列的`開線`標籤與`開線校正`視窗；
操作者步驟見[操作者手冊第 2 節](OPERATOR_MANUAL.md#2-開機與班前檢查)。
工程需要知道：

- **何時要求**：使用相機時每個產品都要。相機就緒（含重新連接）且產品選定後
  自動跳出視窗；切換產品或相機重新連線會丟掉前一次結果，需重新校正。
- **沒有目標亮度的產品**（模型設定沒有 `calibration.target_luma`）：2.1.0 起頂端
  顯示橘色`開線：未設目標亮度`，相機檢測被擋，視窗主按鈕變成
  `設定目標亮度（需 PIN）`。工程放好 Golden Sample、按下並輸入 PIN，會開
  `光源校正`視窗；在即時畫面設定目標與容許範圍並存檔（寫入機種設定，含備份）後，
  視窗變回一般開線校正，再按`已放好，開始校正`。光源校正視窗沒存目標就關掉，
  則維持擋住。這時視窗先帶入 46 ± 1（本站唯一驗證過的目標，即 Cable1/A 的開線
  目標，和`用相機拍`的新產品預設相同），並以橘色提示說明；2.2.2 之前帶的是
  128 ± 4，直接按`自動校正`會把目標定在過曝的亮度。目標不會取自當下畫面：當下的曝光可能就是錯的（2026-12-03 一個新
  部署的產品以設定檔的 51170 µs 拍攝，前幾張全部過曝判 NG）。2.1.0 之前這類產品
  不顯示標籤、不擋檢測。`工程略過（需 PIN）`照常可用。
- **做什麼**：以治具上那一片的全畫面平均亮度把曝光拉到目標（LED 粗調、曝光
  微調），所以一定要放 Golden Sample。結果只在本次 session 有效，**不寫入**
  `config.yaml`；失敗時回到設定檔的曝光。
- **擋什麼**：校正完成前相機檢測無法開始；用保存圖片檢測永遠不受影響。
- **`工程略過（需 PIN）`**：以設定檔的曝光檢測，頂端維持橘色
  `未校正（工程略過）`，並寫入 log。只授權這一次操作，不會開啟工程控制台。
- **與`燈光控制 → 光源校正…`的關係**：光源校正是工程記錄或改寫目標亮度與
  曝光／增益／LED 亮度的工具，會寫入機種設定（含備份）；開線校正只是每次開線把
  當下曝光對準那個目標。手動光源校正存檔後，本次 session 的開線校正曝光會被
  丟棄，以人存下的值為準。
- 開線校正之後的顏色檢查見
  [Golden Sample 開線檢查](../operations/GOLDEN_SAMPLE_PREFLIGHT.md)。

## 6. 新產品或新工位

最快的起點是工程控制台的`新模型`（第 5.3 節）：它會產生權重與基本設定。
以下項目仍要逐一核對後才可投產。

1. 建立：

```text
models/<product>/<area>/<type>/
  config.yaml
  weights/
    <versioned-weight>.pt 或 .onnx
```

2. 模型設定至少核對：

- `weights`；
- `imgsz`、`conf_thres`、`iou_thres`；
- `expected_items`；
- `pipeline`與各 `steps`；
- 位置、顏色與 fail-closed 行為（檢查沒有做成時判 ERROR 或 NG，見下方）；
- `defect_coverage` 的已涵蓋／未涵蓋缺陷；
- `calibration.target_luma`：新產品沒有這一項，第一次用相機開線時會被擋，要在
  Golden Sample 上設定目標亮度（第 5.6 節）。

3. 確保產品、工位、類別名稱與順序在推論、訓練與部署 manifest 中完全一致。

檢查沒有做成時，不會判 PASS：

| 情況 | 結果 |
| --- | --- |
| 模型沒有回傳判定，或回傳不認得的判定 | ERROR |
| 異常分數缺少、不是數字、NaN 或無限大 | ERROR |
| 融合模式的異常模型沒有載入（以前改用 YOLO 單獨判定） | ERROR |
| 位置檢測的設定讀不到（以前當成沒有啟用） | NG |
| 位置檢測已啟用，但有零件缺標準框，或同類零件可用的標準框比應有數量少（以前判 PASS） | NG，原因寫出缺哪些零件 |
4. 執行產品 readiness gate。
5. 以 Golden OK、已知 NG 及整班 dry run 驗收。
6. 保存接受報告與回滾版本。

不得只放入 `best.pt` 就視為完整模型部署。

## 7. 補訓閉環

### 7.1 正式入口

目前正式入口為：

```text
主 GUI
  -> 選擇產品／工位
  -> 停止檢測
  -> 工程控制台
  -> 模型補訓
  -> 開啟資料複核
```

舊文件中的`檔案 > 訓練資料複核與提交`已不是目前 GUI 入口。
根目錄的一鍵批次檔仍可作為獨立備援入口，但日常應從主 GUI 保留正確產品脈絡。

### 7.2 資料路由

| 人工結果 | 路由 |
| --- | --- |
| 框正確的確認 NG、確認空圖 | YOLO 直接訓練 |
| 確認 NG，但各類別框數和 `expected_items` 不同 | LabelImg 補標，並逐張確認後進 YOLO |
| 確認 NG，但顏色檢查也沒過 | 只進顏色校正資料（`color_confirmed_ng`），不進 YOLO |
| 漏檢、誤檢、錯框、錯類 | LabelImg 補標後進 YOLO |
| 顏色誤殺 | 顏色校正資料 |
| 純位置誤殺 | 位置 Golden OK |
| 只有 `POSITION_SHIFT` 的確認 NG | 位置 Golden NG |
| 模糊、過曝、遮擋、無法判定 | 保留稽核，不送訓 |

複核畫面的`確認 NG`存成 `review_outcome=fail`、`review_label=confirmed_ng`，`failure_category`
留空：AI 判對時沒有「AI 錯在哪」可填。其他 `fail` 仍必須有原因。

框數核對用的是該次檢測快照裡的 `expected_items`，和檢測的數量檢查是同一份設定，沒有
另外的門檻。快照沒有這個產品的 `expected_items` 時不核對，送出訊息會寫「沒有檢查框數：
N 張」，直接訓練和送補標的都算在內。`確認 NG`的影像已經有人工標註（`verified_annotation`）時，
重新送出不再核對，保留人工標註；用`要修正`送出的影像重新送出時照舊撤銷並要求重標，舊標註備份在
`.operator_handoff/superseded_ready/`。核對只看數量，看不出顏色互換但數量相同的標註。操作員選「照用」的紀錄在訓練端
工作資料夾的 `label_count_confirmations.jsonl`；有人改過框的紀錄在同資料夾的 `label_corrections.jsonl`，
`確認 NG` 的影像要在裡面才算「有修正」，會啟動補訓。

「顏色檢查也沒過」看的是該次檢測的整體顏色判定。檢測拿掉重複框時會重算這個判定，被拿掉的框只留在
明細當紀錄，不算顏色沒過；沒有整體判定的舊紀錄才看明細。

同一影像以 SHA-256 穩定識別，重複提交不重複累積；人工改判會撤銷過時的
raw/label。詳細語意見
[`Yolo11_auto_train/docs/SEAMLESS_WORKFLOW.md`](../../../Yolo11_auto_train/docs/SEAMLESS_WORKFLOW.md)。

### 7.3 補訓參數

建議值：

| 項目 | 建議值 | 邊界 |
| --- | ---: | --- |
| Epochs | 20 | 以 GUI 驗證範圍為準 |
| 每張原圖增強 | 20 | 0 表示只用原圖 |
| Batch | 8 | GPU 記憶體不足時才下調 |
| 圖片尺寸 | 640 | 改動需重新做精度／效能驗收 |

Epochs、增強數、Batch、imgsz 可記住；位置訓練與啟用選項刻意不記住，
每筆工作都要重新決策。

### 7.4 安全 Gate

固定流程：

```text
人工覆核
-> 標註驗證
-> YOLO 標註感知增強
-> dataset lint/readiness
-> family-aware train/val/test split
-> 從配對且 checksum 正確的現行 PT 續訓
-> YOLO challenger/incumbent 同 test set 比較
-> 選配 Position calibration/validation/gate
-> ONNX/PT 成對驗證
-> 版本化部署
```

最低資料安全下限包括每類有效 instance、train/val/test 圖片與 split 隔離。
產品設定只能提高，不可降低硬性安全下限。

### 7.5 補訓只換模型，檢測規則不變

檢測 2.4.0／訓練 0.8.0 起，補訓（以及現有產品的新模型）只換模型：

- 送出時，檢測端把**產線實際在用的檢測規則**連同指紋寫進交接檔（第 7 版）：有生效發版時是發版快照，
  再換回這台的站點欄位（曝光、增益、存檔等），也就是檢測時實際組出來的設定；沒有生效發版時是
  `config.yaml`。
- 訓練端部署時以這份規則為底，只換權重、模型版本、輸入尺寸、產品與工位名稱；位置設定照位置政策處理
  （關閉的維持關閉，開啟的照位置校準流程）。預期數量、
  檢查流程、線序、重複過濾、顏色檢查與顏色基準、信心門檻都維持不變；評估也用同一個信心門檻。
  驗收關卡（Gate 5）用同一份設定重播；顏色基準和逐色門檻取自**執行當下**生效的發版，沒有發版時用模型資料夾的。
  部署前如果產線換了發版，或送出後改過「要不要檢查顏色」，會停止並請你重新送出。
- 要改這些規則，請在工程頁改，不是改訓練設定檔。
- 之前補訓會用訓練設定檔的規則（Cable1 的五色線序與顏色檢查）重建這些設定，所以 Cable1 以外的產品
  無法補訓；Cable1 本身補訓後也會少掉站上另加的重複過濾。
- **更新工位前**：先在`模型更新進度`確認沒有進行中的補訓或新模型工作（包括等待補標、等待補資料、
  等待同意部署），讓它們跑完或取消，再同時更新檢測與訓練。2.4.0 之前送出的工作沒有帶規則，更新後
  訓練端會拒絕它，而且已送出的批次不一定能原樣重送。
- 規則交給訓練端後，到部署前這段時間在工程頁改並上線的規則，不會進到這次補訓：部署後自動建立的候選
  仍帶送出當時的規則。2.5.0 起，候選的規則和目前產線不同時會標示出來（候選說明、補訓頁第 4 步，
  上線前另跳確認並列出不同的欄位），不會再靜默改回。看到這個警告時，確認是不是要的；不是就重新送出補訓。
  補訓進行中最好不要改這個產品的規則。

## 8. 位置檢測補訓

位置與 YOLO 共用部署交易，但分別通過 YOLO Gate 與 Position Gate。

### 8.1 GUI 選項

`啟用位置檢測補訓`：

- 關閉：`position_training_mode=yolo_only`；
- 開啟：`position_training_mode=calibrate_validate`。

`位置驗證通過後啟用現場位置檢測`：

- 關閉：`position_activation=preserve`；
- 開啟：`position_activation=enable_after_gate`。

若現場位置檢測已啟用，YOLO-only 會在訓練前被阻擋，避免權重改變後沿用不相容
的位置基準。

位置檢測啟用時，應檢元件清單裡的每個零件都要有自己的標準框（`expected_boxes`），
名稱大小寫要完全相同；同類零件有 2 個就要 2 個框（`名稱#0`、`名稱#1`）。在清單加了
零件卻沒有補量標準框，每片都會判 NG，原因顯示「位置檢測缺少標準框」。這時要補齊
設定，不是板子有問題。沒有座標的標準框也算缺。同一片如果還有缺件、多件等其他異常，
畫面會先列那些異常，標準框的原因寫在紀錄檔的 JSON 裡。

### 8.2 校正與 Golden Set 必須分離

| 資料 | 用途 |
| --- | --- |
| calibration images + human YOLO labels | 計算中心、尺寸與容差 |
| Golden OK | 正常品誤殺率 |
| Golden NG | 純位置異常召回率 |

預設要求至少 10 張可用 Golden OK。Golden manifest 只接受：

- `position_false_reject`；
- 只有 `POSITION_SHIFT` 的 `confirmed_ng`。

缺件、錯類、錯框、顏色或混合原因不納入 Position Gate。
校正集與 Golden Set 以 SHA-256 證明不重疊。

### 8.3 `no eligible samples`處理

看到：

```text
Position golden manifest has no eligible samples in the holdout image directory
```

依序檢查：

1. 本次工作是否誤勾位置補訓。
2. manifest 是否有 `position_false_reject`。
3. 確認 NG 是否只有 `POSITION_SHIFT`。
4. 合格影像是否實際存在於 test holdout。
5. calibration 與 holdout 是否因 SHA-256 重疊被排除。
6. 正常樣本是否達 Gate 下限。

資料不足時取消位置補訓或先收集證據，不得把整個 test split 假設為位置 OK。

### 8.4 首次啟用

只有完成以下項目才可用 `enable_after_gate`：

- 真實治具量測；
- 相機、鏡頭、焦距、解析度與方向鎖定；
- Golden OK 重複性；
- 真實位置 NG 或經批准的受控偏移樣本；
- 誤殺率與召回率門檻；
- 權重、位置設定、報告與 manifest 的成對回滾。

完整設定與輸出見
[`POSITION_RETRAINING_DEPLOYMENT.md`](../../../Yolo11_auto_train/docs/POSITION_RETRAINING_DEPLOYMENT.md)。

## 9. 補訓工作狀態與恢復

| 狀態 | 工程判讀 |
| --- | --- |
| 等待處理 | 已建立工作，訓練程序尚未接手。訓練端在接手前停下時會改成`失敗`並寫明原因（訓練 0.6.4 起；之前會一直停在這裡） |
| 累積改善案例 | 資料安全保存但不足以訓練 |
| 等待補標 | LabelImg 工作尚未完成 |
| 準備資料 | 正在 lint、增強或切分 |
| 模型訓練 | 訓練程序持有工作 |
| 品質驗證 | 正在評估 challenger 與 incumbent，接著跑冒煙推論、品質彙整與報告 |
| 部署模型 | 正在發布版本化產物；補訓的最後一步（訓練 0.7.1 起，之前部署排在冒煙推論、品質彙整與報告之前） |
| 部署完成 | 全部 Gate 通過且已部署到站上；只有站點的部署清單記錄了這筆工作才會顯示（訓練 0.7.1 起）。不代表產線已在使用（見下方） |
| 失敗 | 檢查目前說明與 error；舊模型仍保留 |
| 已停止 | 可安全續訓 |
| 心跳中斷 | 先確認原程序，不得立即開第二份 |
| 紀錄損壞 | 保存工作目錄後進行工程調查 |

同一產品／工位最新一筆部署完成的工作，會依權重 SHA-256 比對產線實際使用的版本，
把`部署完成`換成：

- `已部署，尚未上線`：產品有生效中的檢測發版，而該發版鎖定的是別的權重。產線
  會一直使用發版鎖定的模型，直到在`模型補訓`第 4 步驗收自動建立的候選發版、
  第 5 步上線（或在`版本與上線`啟用包含新模型的發版）；
- `部署完成，產線使用中`：生效中的發版鎖定的正是這份權重。

沒有生效中發版的產品維持`部署完成`，下一次檢測直接讀 `config.yaml` 載入新模型。
讀不到站上狀態時，畫面會說無法確認，不會宣稱已上線。

續訓前確認原 PID 不再活動。`繼續這筆補訓`只在 queued、
waiting_annotation、failed 或 cancelled 等可處理狀態啟用。
每一筆補訓的完整輸出都在它的工作資料夾 `worker.log`，續跑會接在後面。訓練開始後離開進度頁、切換語言或
關閉檢測程式，都不會影響訓練。

安全停止以控制要求交給訓練程序，不用 Task Manager 強殺。部署開始寫入站點前收到的停止會讓這次不部署、
顯示`已停止`；開始寫入後才收到的停止不會中斷寫入，部署完成後顯示`部署完成`並註明停止來得太晚（訓練 0.7.1 起；
之前一律顯示`已停止`，即使新模型已經寫入站點）。

常見失敗：

| 訊息 | 原因與處置 |
| --- | --- |
| `already has an active training job` | 已有同產品／工位工作；回到進度頁續用原工作 |
| `無法讀取這個訓練工作，未開始訓練` | 交接檔沒通過訓練端的檢查，error 是原因（例如 `training_options.epochs must be between 20 and 300.`）。重試同一筆會再失敗；修正原因後重新送出 |
| `訓練環境檢查失敗，未開始訓練` | 訓練用的 Python 環境不符合鎖定版本；在這台電腦執行訓練專案的 `open_operator_training.bat --check` 看缺什麼 |
| `訓練程式啟動失敗，未開始訓練` | 訓練視窗在接手工作前就結束（包含程式當掉）；輸出在工作資料夾的 `worker.log` |
| `模型正在部署（09:12 開始），請稍後再試` | 訓練端正在寫入站點。如果確定沒有部署在進行（例如部署中電腦當掉），重新部署一次會自動清掉殘留的鎖 |
| `模型正在部署或被其他人切換，請稍後再試` | 鎖沒有記錄是誰上的（檢測程式或舊版訓練端），不會自動清。確定沒有人在使用後，由工程師刪除訊息裡的資料夾 |
| `Training was not started` | 檢查 handoff、標註與啟動程序 |
| `部署沒有留下屬於本工作的紀錄` | 流程跑完，但站點的部署清單沒有這筆工作的新紀錄（例如部署被關掉或略過）；站點沒有換模型。檢查訓練設定的 deploy 與 worker log（訓練 0.7.1 起；之前會顯示部署完成） |
| `收到停止要求時已在寫入站點，模型已部署完成` | 不是錯誤：停止來得太晚，新模型已部署，照部署完成處理 |
| `站上已有這個產品的設定，但這份補訓沒有帶產線規則` | 交接檔是檢測 2.4.0 之前送出的（第 6 版），沒有帶產線規則，訓練端不會用訓練設定檔的規則代替（訓練 0.8.0 起）。在目前的檢測端重新選取樣本送出；見 §7.5「更新工位前」 |
| `站上這個產品沒有位置檢測設定` | 新模型建的產品沒有寫入「位置檢測關閉」（例如同意部署時不在工程控制台內）。在工程頁關閉位置檢測後重新送出補訓（訓練 0.8.0 起；之前誤報為缺位置樣本） |
| `Identical images have conflicting labels` | 同 SHA-256 圖片標註衝突；人工統一真值 |
| `Position golden manifest has no eligible samples` | 依第 8.3 節補位置專用證據 |
| 品質比較未通過 | 保留 incumbent；分析 precision/recall/mAP 與案例 |
| 缺少 PT／部署紀錄 | ONNX 沒有配對 training PT；禁止冒用基礎模型續訓 |

## 10. 檢測組合版本、切換與回滾

`版本與上線`頁只在停止檢測後操作。正式切換以完整組合為單位：

1. 選產品、工位與 Pipeline Template。
2. 核對每個元件版本、來源、checksum、驗收報告與啟用限制。
3. 依驗證結果選擇完整上線、限定試用或具名風險接受。
4. 清除模型 cache 並重新載入。
5. 以 Golden OK 與已知 NG 驗證。

回滾必須退回前一完整發布組合。位置檢測組合至少同時包含：

- runtime weight；
- training PT；
- 模型 `config.yaml`；
- position config；
- deployment manifest；
- Position Gate／validation 報告。

不可只把檔名改回 `best.pt`。完整程序見
[模型組合驗收與發布](../model_lifecycle/MODEL_COMBINATION_ACCEPTANCE.md)及
[發布與回滾 SOP](../operations/RELEASE_ROLLBACK_SOP.md)。

## 11. 檢測資料庫與 Excel

資料庫：

```text
Result/inspection_records.sqlite3
```

目前 schema v3 主要資料表：

- `inspections`；
- `ai_predictions`；
- `inspection_artifacts`；
- `review_events`；
- `maintenance_events`；
- `inspection_sync_outbox`。

啟動時會做 integrity check、版本化 migration，並在 migration 前備份。
檢測與複核更新和 outbox revision 在同一交易提交。

每筆檢測都記錄判定當下生效的檢測發版（`inspections.inspection_release`，紀錄頁
與 Excel 顯示為`檢測發版`）：

| 顯示 | 資料庫的值 | 意義 |
| --- | --- | --- |
| `inspection-v1.0.10`（例） | 版本名稱 | 用這一版發版判的 |
| 未發版 | `UNRELEASED` | 當時沒有生效的發版，用產品自己的設定判的 |
| 未記錄 | 空白 | 這個欄位出現之前的紀錄，或由舊版程式寫入；不會回填 |

加這個欄位不會改 schema 版本，程式退回 2.6.0 仍可開啟並寫入同一個資料庫。

歷史結果重建索引：

```powershell
python -m tools.rebuild_inspection_database
```

本章與第 12 章的指令會自己找到正式的 Result，不要加 `--result-root`。如果指定的
資料夾沒有檢測資料庫，或是舊手冊寫的 `yolo11_inference\Result`，指令會停下來、不變更
任何資料、顯示正式資料的位置，並以代碼 2 結束。正式 Result 的資料庫遺失時，仍可在原位置還原或重建。

GUI Excel 匯出讀取 SQLite 一致性快照，分成摘要、明細、原因三張工作表。
它不取代 SQLite、原圖或正式備份。

## 12. 備份、保存與還原

### 12.1 手動驗證備份

```powershell
python -m tools.maintain_inspection_data `
  --backup-only
```

### 12.2 保存政策預覽

預設不自動刪圖。先執行 dry-run：

```powershell
python -m tools.maintain_inspection_data
```

審核 JSON 候選後才可：

```powershell
python -m tools.maintain_inspection_data --apply
```

Apply 前會建立資料庫備份。工具只處理 Result 下已知影像 artifact，不刪除
SQLite metadata、review events、JSON、Excel 或 Result 外檔案。

### 12.3 還原

先驗證，不變更目前資料庫：

```powershell
python -m tools.restore_inspection_database `
  --backup ..\Result\database_backups\<backup>.sqlite3.bak
```

確認所有使用同一 Result 的 GUI 都已關閉，再執行：

```powershell
python -m tools.restore_inspection_database `
  --backup ..\Result\database_backups\<backup>.sqlite3.bak `
  --confirm-application-closed
```

還原前會再備份目前資料庫。若無法證明所有程式已關閉，不得執行 restore。

## 13. 公司伺服器同步

### 13.1 站點設定

```yaml
inspection_sync_enabled: true
inspection_sync_endpoint: "https://inspection-api.company/api/v1/inspections"
inspection_sync_api_token_env: "YOLO11_INSPECTION_SYNC_TOKEN"
inspection_sync_timeout_seconds: 10
inspection_sync_interval_seconds: 30
inspection_sync_batch_size: 20
inspection_sync_max_attempts: 12
inspection_sync_allow_insecure_http: false
```

Token 由 IT 放在 Windows 環境，不寫進 YAML：

```powershell
setx YOLO11_INSPECTION_SYNC_TOKEN "<IT issued token>"
```

重新登入 Windows 或重啟承載 GUI 的程序後才會讀到新的環境變數。

### 13.2 API 必備契約

- HTTPS（HTTP 只允許 localhost 測試或明確工程例外）；
- Bearer Token；
- `Idempotency-Key=<inspection_id>`；
- `X-Inspection-Revision=<revision>`；
- 同 inspection/revision 重送必須回同一成功結果；
- 只有較新 revision 可更新公司資料；
- 2xx 必須代表公司端交易已提交。

目前只同步 metadata、predictions、複核狀態與站點檔案路徑，不傳影像 bytes。
影像上傳需另設 checksummed object-storage 契約。

### 13.3 管理與故障處理

```powershell
python -m tools.inspection_sync_admin
```

先修復網路、憑證、Token 或 API 後，才重排 dead-letter：

```powershell
python -m tools.inspection_sync_admin --retry-dead
```

不要為了清除紅色狀態直接刪除 outbox。完整伺服器契約與試點步驟見
[公司同步文件](../data/COMPANY_SERVER_SYNC.md)。

## 14. 日常監控

每日：

- Result 可寫；
- 磁碟空間；
- 最近備份時間；
- ERROR、連續 NG 與異常原因分布；
- 同步 pending/dead；
- 補訓是否存在 unresponsive 或 active 重複工作。

每週：

- Golden OK 重複性；
- 已知 NG 召回；
- 誤殺／漏檢趨勢；
- 模型版本與現場通知一致；
- 備份可讀性抽查。

每次 release：

```powershell
python -m tools.production_preflight `
  --config config.yaml `
  --backup-restore-drill
```

並保存 JSON 版本：

```powershell
python -m tools.production_preflight `
  --config config.yaml `
  --backup-restore-drill `
  --output-json ..\release_artifacts\production_preflight.json
```

`--output-json` 會原子寫入含 schema version、精確 config SHA-256 與備份驗證
資訊的稽核證據；輸出必須放在 `Result` 樹外。`--json` 僅是相容用的 console
輸出，不可取代歸檔證據。

## 15. 事故處理

### 15.1 產線優先原則

1. 隔離最後已知正常時間之後的產品。
2. 停止自動模式並保留畫面、log、inspection ID 與版本。
3. 不刪除或覆蓋失敗 release。
4. 先判斷是實物、光學、相機、模型、設定、磁碟、資料庫或網路。
5. 需要回滾時以完整 release 單位回復。
6. 驗證 Golden OK 與已知 NG 後再恢復。

### 15.2 不同故障域

| 故障域 | 證據 |
| --- | --- |
| 相機／網路 | camera diagnostics、SDK error、grab preflight |
| 模型／設定 | model version、config checksum、load error |
| 品質 | inspection ID、原圖、標註圖、原因、人工真值 |
| 儲存／DB | free disk、integrity check、最近備份 |
| 補訓 | job ID、status.json、current task、heartbeat、error |
| 公司同步 | pending/dead、HTTP 狀態、伺服器 request ID |

模型檔在載入設定時就會檢查。從 2.0.0 起，已啟用的顏色檢查或 anomalib 缺少檔案時，該次檢測以
`ERROR`（畫面上的`系統異常`）結束並指出檔名，不再關掉該項檢查後照樣判定（規格書 GAP-02；
以前把顏色模型移走重播，兩片顏色 NG 的板子會變成 PASS）：

| 錯誤訊息 | 原因 | 處理 |
| --- | --- | --- |
| `Color model not found: <路徑>` | `enable_color_check` 開啟，但 `color_model_path` 指向的檔案不存在 | 還原該路徑的檔案（備份或重新部署） |
| `enable_color_check is on for <產品>/<區域> but color_model_path is not set` | 開了顏色檢查，卻沒有設定模型路徑 | 補上 `color_model_path` |
| `Anomalib checkpoint not found: <路徑>` | `enable_anomalib` 開啟，但 checkpoint 不存在 | 還原或重新部署 anomalib 模型包（必須帶訓練端的相容性戳記） |
| `enable_anomalib is on for <產品>/<區域> but no anomalib ckpt_path is configured` | 開了 anomalib，卻沒有設定 checkpoint | 補上 `anomalib_config.models.<產品>.<區域>.ckpt_path` |

- 不要為了讓產線繼續跑而關掉 `enable_color_check` 或 `enable_anomalib`；那等於在沒有該項檢查的情況下放行。
  要停用某項檢查，走第 3 節的設定變更控制。
- 產品有生效中的檢測發版時，檢查的是發版設定快照裡的 `color_model_path`。即使發版另存了一份顏色模型，
  這個路徑的檔案不存在時仍會停止。
- `YOLO weights not found` 一直都是同樣的處理：還原或重新部署權重。

anomalib 模型還要通過訓練專案寫的相容性戳記。從 2.0.1 起也比對 `input_transform`：工位會先把畫面
letterbox 成 `imgsz`、補黑邊、存成 JPEG 才交給 anomalib，用別種影像訓練的模型會對每張畫面都打接近 1.0 分
（規格書 GAP-19）。不符時同樣以 ERROR 結束：

| 錯誤訊息開頭 | 原因 | 處理 |
| --- | --- | --- |
| `The model's compatibility stamp has no input_transform` | 模型包是 Yolo11_auto_train 0.5.0 以前打包的，例如 repo 內的 PCBA1/B | 用 0.5.0 以上重新訓練並部署 |
| `The model was trained on a different picture than this station feeds it` | 訓練時的格式與工位不同，訊息會列出不同的欄位（例如 `size`） | 依欄位重新訓練；若是工位的 `imgsz` 被改過，改回原值 |

建置驗證的 `--check-anomalib` 遇到這類模型只會列出「loads but the station refuses it」，不會讓建置失敗；
其他戳記問題仍會讓建置失敗。

禁止在支援 log 中記錄 API Token 或其他憑證。

## 16. 發布驗收

程式可啟動不等於可無人值守生產。每個產品／工位至少完成：

```text
[ ] runtime 與相機預檢 PASS
[ ] production preflight 無未接受的 FAIL/WARN
[ ] 模型與設定 checksum 已保存
[ ] Golden OK 重複性完成
[ ] 已知 NG 原因符合預期
[ ] 位置／顏色 Gate 依實際啟用功能完成
[ ] 一班 dry run 與人工複核完成
[ ] Excel／SQLite／備份可讀
[ ] 公司同步（若在範圍內）完成離線重連與去重測試
[ ] 回滾 release 已保存並演練
[ ] 操作者、工程、IT 責任人與聯絡方式已填寫
```

相機、光源、治具或產品清單定案（或定案後又更換）時，亮度、顏色基準、驗收集與開線
參考值都要依序重建。順序、每步的紀錄與通過條件見
[正式上線檢查表](../operations/PRODUCTION_GO_LIVE_CHECKLIST.md)第一部分。

## 17. 文件維護規則

以下變更必須同一個 release 更新文件：

- GUI 入口、按鈕或角色權限；
- config key、預設值或 schema；
- 補訓／位置 Gate；
- SQLite schema、保存或還原；
- 公司 API schema、認證或重試規則；
- release、部署或回滾方式。

文件核對方式：

1. 按操作者手冊完成一次圖片單次檢測。
2. 按操作者手冊查詢並匯出一次 Excel。
3. 建立測試複核工作但不部署。
4. 按工程手冊執行 preflight 與備份驗證。
5. 對照 `config.example.yaml`與 GUI 實際文字。

## 18. 專題文件

- [文件總索引](../DOCUMENTATION_INDEX.md)
- [Windows 部署 SOP](../operations/WINDOWS_DEPLOYMENT_SOP.md)
- [發布與回滾 SOP](../operations/RELEASE_ROLLBACK_SOP.md)
- [正式上線檢查表](../operations/PRODUCTION_GO_LIVE_CHECKLIST.md)
- [資料庫、備份與保存](../data/INSPECTION_DATABASE.md)
- [公司伺服器同步](../data/COMPANY_SERVER_SYNC.md)
- [相機診斷](../operations/CAMERA_RUNTIME_DIAGNOSTICS.md)
- [誤判與漏檢處理](../operations/MISJUDGE_TRIAGE_SOP.md)
- [Golden Sample 開線檢查](../operations/GOLDEN_SAMPLE_PREFLIGHT.md)
- [顏色覆核與校正](../model_lifecycle/COLOR_REVIEW_CALIBRATION.md)
- [模型組合驗收與發布](../model_lifecycle/MODEL_COMBINATION_ACCEPTANCE.md)
- [補訓閉環](../../../Yolo11_auto_train/docs/SEAMLESS_WORKFLOW.md)
- [位置補訓與部署](../../../Yolo11_auto_train/docs/POSITION_RETRAINING_DEPLOYMENT.md)

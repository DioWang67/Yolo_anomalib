# Production Go-Live Checklist（正式上線檢查表）

角色操作先閱讀：

- [操作者手冊](../manuals/OPERATOR_MANUAL.md)
- [工程維運手冊](../manuals/ENGINEERING_MANUAL.md)

本檔分兩部分：

- **第一部分：環境定案後的上線順序**（所有產品）。相機、光源、治具與產品清單定案後，
  亮度、顏色基準、驗收集與開線參考值都要在定案環境重新建立。這部分排出相依順序，
  並寫明每一步用的工具、要記錄的內容和通過條件。
- **第二部分：工具指令與 PCBA 試產補充**（2026-05 的試產清單）。站別預檢、設定檢查與
  回饋迴圈的指令都在這裡，第一部分會引用。

操作細節不在本檔重寫，請照各步引用的文件做。指令都在 `yolo11_inference` 目錄、
用工位的推論環境執行。

## 第一部分：環境定案後的上線順序

### 可上線的定義

下列條件全部成立，才算可上線：

1. 每個要上線的產品／工位，生效中的檢測發版都是 **TESTED**，並以 **完整上線** 啟用；
   不是「風險接受」或「限定試用」。
2. 驗收集是在定案環境拍的；組合驗收矩陣沒有未說明的誤殺或漏檢。
3. 一班試跑中，每一筆 FAIL 都有已確認的原因（確實是不良，或已登記的誤判）。
4. `production_preflight --strict` 沒有未接受的 FAIL／WARN；備份還原演練通過。
5. 回滾目標（前一個完整發版）存在，且演練過一次。
6. 第 12 步的簽核欄位已填。

### 不在本清單範圍

- 自動訓練（autotrain）：維持關閉。要啟用必須另外決定。
- 公司同步、保存期限清理、融合模式：功能凍結中。只有產品範圍表標明要用時才納入；
  公司同步的要求見第二部分。
- PCBA1 的異常偵測（anomalib）：門檻還沒用異常樣本驗證過，版本化部署與驗收重播也還沒有
  （工作區規格書 GAP-16）。這些解決前不列入可上線範圍。
- LED 各站：凍結。

### 第 0 步：凍結環境並建立產品範圍表

從這一步起，環境不再改動。定案後若又有改動，依本部分最後的「重做對照表」回頭重做。

- [ ] 填寫**產品範圍表**：列出要上線的產品／工位，以及各自啟用的檢查。

  | 產品 | 工位 | 數量（expected_items） | 顏色 | 位置 | 異常偵測 | 自動觸發 | 備註 |
  |---|---|---|---|---|---|---|---|
  | | | | | | | | |

- [ ] 記錄硬體與安裝，寫入 [校正變更紀錄](../records/CALIBRATION_CHANGE_LOG.md) 或另建的定案紀錄：
  - 相機型號與序號、鏡頭型號、光圈與對焦（**鎖住鏡頭環**）、工作距離；
  - 光源型號、控制器、安裝位置、遮光狀況；
  - 治具版本與定位方式。
- [ ] 記錄**程式不會設定**的相機參數：白平衡（模式與 R/G/B 值）、GainAuto、Gamma、
  ExposureAuto、像素格式。程式只設定曝光、增益與 LED，其餘以相機內儲存的值為準。
  在 MVS 確認後存入相機的 UserSet，並設為開機預設。
- [ ] 工位 Python 環境：依目前的鎖定檔（`requirements.txt`）確認或重建，然後凍結，
  並記下 `pip freeze` 輸出的雜湊。之後升級套件就等於改了環境（見重做對照表）。
- [ ] 工位程式碼：記下 workspace、推論、訓練三個 repo 的 commit 與版本號。

**通過條件**：範圍表已填；上述數值都有紀錄，紀錄寫明日期與記錄人。

### 第 1 步：相機與光學驗證

- [ ] `python GUI.py --check-hikrobot-runtime`
- [ ] `python GUI.py --check-camera-grab`

  兩項結果的判讀見 [Camera Runtime Diagnostics](CAMERA_RUNTIME_DIAGNOSTICS.md)。從原始碼執行的
  工位用上面的寫法；打包版用 `yolo11_inference.exe` 加相同參數。
- [ ] 實拍確認：對焦清楚，細部紋理可辨認；沒有反光熱點；畫面內沒有其他光源。
- [ ] 連拍 5 張，確認每張都是當下的新畫面，沒有延遲（2.1.3 修過的舊畫面問題不再出現）。

**通過條件**：兩項檢查都通過；存一張實拍影像作為定案參考。

### 第 2 步：每個產品設定目標亮度，並通過開線校正

照 [誤判分流 SOP 第 8 節](MISJUDGE_TRIAGE_SOP.md)的「建立基準」，以及工程維運手冊 §5.6「開線校正」。

- [ ] 每個產品都要放 **Golden Sample**，不要隨手拿一片板子。開線校正會把整個畫面的亮度拉到
  目標值，放錯板子，曝光就會校錯。
- [ ] `燈光控制 → 光源校正` → `記錄目前值`：寫入 `calibration.target_luma`、曝光、增益、LED。
- [ ] 再跑一次開線校正，確認會收斂，也沒有被擋下。

**要記錄**：每個產品的 target_luma、曝光、增益、LED%，以及 Golden Sample 編號。
**通過條件**：每個產品的開線校正都一次就收斂。

### 第 3 步：自動觸發校正（範圍表有勾才做）

照工程維運手冊 §5.4「自動觸發校正」的 8 個步驟：取樣空框 → 取樣產品 → 套用閾值 → 驗證。

**通過條件**：空框、正常品、移除動作各試 5 次，觸發都正確，沒有誤觸發也沒有漏觸發。

### 第 4 步：在定案環境拍驗收集

驗收集是第 5～8 步共用的依據，所以要先拍。

- [ ] 每個產品都在定案環境下拍：
  - 良品：至少 10 片不同的實體，不是同一片拍很多次；
  - 每種要抓的不良各 2～3 片，例如缺件、錯位、反向，依產品而定；
  - 有顏色檢查的產品，要有**真實的顏色不良**。沒有的話，顏色逃逸率只能記為 UNKNOWN。
- [ ] 用 `start_model_acceptance.bat` 匯入，並**逐張確認真值**。流程見各驗收集資料夾
  （`station_data/yolo11_inference/acceptance/<產品>/<工位>/`）裡的 README。
- [ ] 不要把定案前的舊驗收集混進來：先匯出 ZIP 備份，再建立新的一組。

**要記錄**：每個產品的良品數、各種不良的數量、拍攝日期。
**通過條件**：每張的真值都已確認，沒有「未確認」的樣本。

### 第 5 步：判斷模型要不要補訓

先用現行模型重播第 4 步的驗收集。不要預設一定要補訓。

- [ ] 驗收工具 → `測試組合`選第一項「產線目前使用：…」→ `全部重新推論`，看 YOLO 層的漏檢與誤檢
  （只看元件框；顏色留給第 6 步）。補訓部署後要看新模型，改選「模型資料夾的設定」。
- [ ] 只有漏檢或誤檢超出可接受範圍時才補訓：
  - 現有產品：`工程控制台 → 模型補訓`。補訓只換模型，產線的檢測規則不變（工程維運手冊 §7.5）。
  - 新產品：`工程控制台 → 新模型`，訓練完成後由工程端核准部署（工程維運手冊 §5.3）。
- [ ] 補訓或新模型部署之後**還沒有上線**。已有生效發版的產品，要等第 8 步啟用新發版，
  產線才會換成新模型。

**要記錄**：採用的 YOLO 版本號；有補訓的話，記下工作 ID。
**通過條件**：重播結果沒有未說明的框層漏檢。

### 第 6 步：重建顏色基準（範圍表有勾顏色的產品）

照 [模型組合驗收與發布](../model_lifecycle/MODEL_COMBINATION_ACCEPTANCE.md) §5，以及
[顏色失敗覆核與門檻校正](../model_lifecycle/COLOR_REVIEW_CALIBRATION.md)的「完整顏色基準重建」。

- [ ] `工程控制台 → 版本與上線 → 候選組合 → 顯示進階組成設定 → 重建完整顏色基準`，
  指定第 5 步採用的 YOLO 版本。
- [ ] 每色至少 30 個 crop、5 個 holdout。數量不夠就回第 4 步多拍良品。
- [ ] 逐色審查 crop 數、holdout 正確率與中心漂移。狀態必須是 `READY`；如果是 `REVIEW_REQUIRED`，
  要寫下審查結論。
- [ ] 定案前的任何顏色基準與門檻都不要沿用，包括黑色門檻：v6 契約下必須在工位上重新量測。
- [ ] 用「新模型」建立的產品，線序與顏色檢查預設是關閉的。要啟用的話，基準必須在工位上量，
  不可用訓練資料的統計（工程維運手冊 §5.3「用相機拍」）。

**要記錄**：基準候選 ID；每色的 crop 數與 holdout 正確率。
**通過條件**：每個有顏色檢查的產品，都有 `READY` 的基準候選；或是 `REVIEW_REQUIRED`，但已寫下審查結論。

### 第 7 步：位置檢查（範圍表有勾位置的產品）

- [ ] 在實際治具上量 `expected_boxes`，不要沿用定案前的數值。
- [ ] 準備位置 Golden OK，跑 Position Gate，保存報告。
- [ ] 用「新模型」建立的產品，位置檢查預設是關閉的。要啟用就在這一步設定並驗證。

**通過條件**：Position Gate 通過，報告已保存。

### 第 8 步：組合驗收，建立並啟用發版

照 [模型組合驗收與發布](../model_lifecycle/MODEL_COMBINATION_ACCEPTANCE.md) §3.2、§6，以及工程維運手冊 §10。

- [ ] 用第 4 步的驗收集跑 **YOLO × 顏色組合矩陣**，比較候選組合與現行組合（標示`產線使用中`的那一組）。
- [ ] `建立基準快照`。之後的任何改動，都和這份快照比較。
- [ ] 建立 DRAFT 發版，通過組合驗收後成為 TESTED。
- [ ] 停止檢測，以 **完整上線** 啟用。原本以「風險接受」或「限定試用」啟用的發版，都要被取代。
- [ ] 到 `模型補訓` 頁確認顯示「產線使用中：<新的發版 ID>」。不能是舊的發版，也不能是「未發版」。
- [ ] 有顏色檢查的產品：把 `color_baseline_algorithm_enforcement` 設為 `strict`
  （[模型組合驗收與發布](../model_lifecycle/MODEL_COMBINATION_ACCEPTANCE.md) §5.3 第 4 步）。

**要記錄**：每個產品的發版 ID、啟用模式、驗收報告路徑、快照 ID。
**通過條件**：每個要上線的產品都是 TESTED，並以完整上線啟用。

### 第 9 步：開線參考值、預檢與備援

這一步的參考值都綁在第 8 步已上線的顏色設定上，所以要在啟用之後才做。

- [ ] Golden Sample 開線檢查：照 [Golden sample 開線穩定性檢查](GOLDEN_SAMPLE_PREFLIGHT.md)的
  「首次建立正常基準」（需要工程 PIN；收集 5 次 → 接受上限 → 儲存）。
  更換基準時，系統會封存舊基準。
- [ ] `python tools/color_preflight.py --product <P> --area <A> --record-reference --operator <姓名>`
  （[模型組合驗收與發布](../model_lifecycle/MODEL_COMBINATION_ACCEPTANCE.md) §5.3 第 5 步）。
  不做的話，每班開線都會出現「參考已過期」的 WARN。
- [ ] 設定檢查與站別預檢：指令見第二部分的 Station-wide preflight 與 Run the config gate。
  每個產品都要跑一次；預檢要加上 `--backup-restore-drill --strict --output-json <報告路徑>`。
- [ ] 保存模型與設定的 checksum：照 [發布與回滾 SOP](RELEASE_ROLLBACK_SOP.md)「Record Checksums」。

**通過條件**：設定檢查與預檢沒有未接受的 FAIL／WARN；Golden Sample 基準已儲存；
color_preflight 的判定是 `OK`。

### 第 10 步：封存定案前的資料

在試跑之前做，正式統計才不會混入定案前的資料。

- [ ] 停止檢測，把定案前的 `Result/`（含 `inspection_records.sqlite3` 與 Excel）、工位 log、
  顏色覆核資料整包移到工位外的封存位置。附上 README，寫明內容與日期。
- [ ] 重新啟動，確認系統會建立新的空資料庫；檢測與 Excel 匯出都正常。
- [ ] 定案前留下的補訓工作已取消或隱藏，不會出現在待辦中。

**通過條件**：新的 Result 裡只有定案後的資料，查詢與匯出都正常。

### 第 11 步：一班試跑與 FAIL 檢討

照 [誤判分流 SOP](MISJUDGE_TRIAGE_SOP.md) 第 3、4 節。

- [ ] 依操作者手冊開線（開線校正 → 顏色開線檢查），跑滿一班，全程有人在旁觀察。
- [ ] 每一筆 FAIL 都要歸類：確實是不良、誤判（寫下原因碼）或操作問題。
- [ ] 收集 FAIL 與抽查 PASS 的指令，見第二部分的 Feedback Loop。
- [ ] 抽查 Excel 與 SQLite 的內容，確認和畫面上的結果一致。

**通過條件**（數值由上線負責人在試跑前決定並填入）：

| 項目 | 建議 | 決定值 |
|---|---|---|
| 無法解釋的 FAIL | 0 筆 | |
| 誤判率（誤殺／總數） | 由負責人決定 | |
| 已知不良的漏檢 | 0 筆 | |

誤判超出標準時，依原因回頭：亮度或治具問題回第 2 步；顏色問題回第 6 步；模型問題回第 5 步。
修正後，從回到的那一步往下全部重做。

### 第 12 步：回滾演練與簽核

- [ ] 回滾演練：試跑結束後，在停止檢測的狀態下啟用前一個完整發版，確認可以切換，
  再切回新發版。回滾以完整組合為單位，不要只換權重檔。
- [ ] 填寫操作者、工程、IT 的責任人與聯絡方式。這些寫在工位紀錄，不要寫進 repo。
- [ ] 簽核：

  | 項目 | 結果 | 簽核人 | 日期 |
  |---|---|---|---|
  | 環境定案紀錄（第 0 步） | | | |
  | 發版 ID 與驗收報告（第 8 步） | | | |
  | 設定檢查與預檢報告（第 9 步） | | | |
  | 試跑 FAIL 檢討（第 11 步） | | | |
  | 回滾演練（第 12 步） | | | |

### 重做對照表：定案後又改了什麼，從哪一步重做

| 改動 | 從哪一步開始重做 |
|---|---|
| 相機、鏡頭、光圈或對焦、工作距離 | 第 1 步 |
| 光源、遮光、相機白平衡或 Gamma | 第 1 步（顏色基準一定要重建） |
| 治具 | 第 2 步；有位置檢查的產品，第 7 步也要重做 |
| 只換模型（補訓） | 第 5 步的重播 → 第 8 步 → 第 9 步的參考值 |
| 只調顏色門檻（逐色修訂） | 第 8 步 → 第 9 步 |
| Python 套件升級 | 第 8 步的組合重播 → 第 9 步的預檢 |
| 推論程式升版 | 看 CHANGELOG：有改判定、顏色或取像的版本，從第 8 步開始 |
| 新增產品 | 對該產品從第 2 步開始 |
| LED 慢慢老化、亮度下降 | 不必重建，開線校正會補償；color_preflight 出現 WARN 時再回第 2 步 |

### 已知限制

- 補訓在提交工作時就固定了檢測規則。提交之後在工程頁改並上線的規則，不會進到這次補訓；部署後的
  自動候選會標示和產線不同的規則（2.5.0 起），上線前要確認。補訓期間最好不要調整同一產品的檢測規則。
- 有生效組合的產品，在工程頁改規則參數會建立候選組合，驗收並上線後才生效；存檔開關與輸出資料夾
  存檔後立即生效（2.5.0 起；之前存檔開關與 `fail_on_unexpected` 寫在模型設定裡不會生效，GAP-07）。

## 第二部分：工具指令與 PCBA 試產補充

### Station-wide preflight

Run this before product-specific acceptance:

```powershell
python -m tools.production_preflight --config config.yaml --backup-restore-drill
```

`FAIL` always blocks release. `WARN` requires a named engineering acceptance
for a supervised pilot. When company synchronization is in rollout scope, run
with `--strict`; it must return only `PASS`, and the offline/reconnect and
duplicate-prevention pilot in `docs/data/COMPANY_SERVER_SYNC.md` is mandatory:

```powershell
python -m tools.production_preflight --config config.yaml --backup-restore-drill --strict
```

要產生可稽核證據，請另外傳入 `--output-json <Result 樹外的 path>`。報告會以 atomic replace
寫入並記錄精確 config SHA-256。設定檢查為 PASS 不代表公司伺服器 live handshake
或重送冪等性已通過。

When company synchronization is explicitly outside the current rollout,
`company_sync_configuration: WARN` documents that limitation. It is not
permission to claim company-server integration is complete.

This checklist targets controlled PCBA inspection rollout. Passing it means the system is ready for pilot production, not that all AOI defect classes are solved.

### Required Before Pilot (PCBA)

- [ ] Product and area names are fixed.
- [ ] Model weights exist on the production machine.
- [ ] `expected_items` matches the BOM / inspection scope.
- [ ] `position_config.<product>.<area>.enabled` is true.
- [ ] `expected_boxes` are measured from the real fixture and camera setup.
- [ ] `save_original`, `save_annotated`, and `save_crops` are enabled.
- [ ] `fail_on_unexpected` is enabled.

  上面兩項：有生效組合時，檢查的是組合快照加站點欄位（`production_readiness_check.py` 2.5.0 起會讀組合）。
- [ ] Camera, lens, lighting, and fixture settings are locked.
- [ ] 已記錄 `calibration.target_luma`，並以 Golden Sample 通過開線校正。
- [ ] Golden board images pass consistently.
- [ ] Known NG samples fail with correct reason codes.
- [ ] At least one shift-long dry run has review manifest output.
- [ ] `docs/pilot/PCBA_PILOT_ACCEPTANCE_TEMPLATE.md` is filled for each product/area.
- [ ] Operator review labels are defined: `confirmed_ng`, `false_positive`, `false_negative`, `uncertain`.
- [ ] Operator and engineering owners have reviewed the current role manuals.
- [ ] Inspection database integrity and backup/restore drill pass.
- [ ] Excel export was opened and spot-checked against SQLite records.
- [ ] Company sync is either accepted as out-of-scope or passes the strict
      offline/reconnect/idempotency pilot.
- [ ] Rollback model/config path is documented.

Run the config gate:

```powershell
python tools\production_readiness_check.py --config config.yaml --product PCBA --area TOP --output-json readiness_report_PCBA_TOP.json
```

Blocking `FAIL` checks should be resolved before production use. `WARN` checks can be accepted only with an explicit engineering note.

The repository root `config.yaml` is a base LED-oriented config and does not currently pass the PCBA readiness gate. For PCBA pilot, create a real product config first; see `docs/pilot/PCBA_PILOT_GUIDE.md`.

### Current PCBA1 Gate Result

Checked on 2026-05-18:

- `models/PCBA1/A/yolo/config.yaml`: no blocking `FAIL`.
- `models/PCBA1/B/yolo/config.yaml`: no blocking `FAIL`.

Remaining warnings:

- PCBA1 A effective IoU tolerance is `0.0106`, which is too loose unless accepted by measured pilot data.
- PCBA1 A has `missing_slot_check` disabled.
- PCBA1 B position tolerance is `10.27%`, which is wide for production position validation.
- PCBA1 B has no `missing_slot_check` configured.

Do not mark unattended production ready until these warnings are either fixed or explicitly accepted after golden board, known NG, and dry-run validation.

### Feedback Loop

1. Collect review manifest:

```powershell
python tools\collect_review_cases.py --product PCBA --area TOP `
  --start-time <ISO-8601> --end-time <ISO-8601> --include-pass --strict-evidence `
  --output-csv ..\release_artifacts\yolo11_inference\review_manifest_PCBA_TOP.csv `
  --output-json ..\release_artifacts\yolo11_inference\review_manifest_PCBA_TOP.json
```

2. Fill `review_label` and `review_note`.

3. Export reviewed images for annotation:

```powershell
python tools\export_review_dataset.py `
  --manifest-csv ..\release_artifacts\yolo11_inference\review_manifest_PCBA_TOP.csv `
  --output-dir ..\Yolo11_auto_train\data\pcba_review
```

4. Annotate `raw/images` and `raw/labels`, then run the Yolo11_auto_train pipeline.

5. Build the pilot acceptance summary:

```powershell
python tools\pilot_acceptance_report.py --product PCBA --area TOP `
  --readiness-json readiness_report_PCBA_TOP.json `
  --review-manifest-csv ..\release_artifacts\yolo11_inference\review_manifest_PCBA_TOP.csv `
  --output-json ..\release_artifacts\yolo11_inference\pilot_acceptance_summary_PCBA_TOP.json `
  --output-md ..\release_artifacts\yolo11_inference\pilot_acceptance_summary_PCBA_TOP.md
```

The product, area, and time window must identify the same pilot scope in every
command. Never build a station-specific summary from the unfiltered global
manifest. These commands run from `yolo11_inference`; omitting `--result-root`
uses the canonical path from the paired workspace manifest.

此命令採 fail-closed：`NO_GO` 與 `HOLD` recommendation 會回傳非零 exit code。
即使 exit code 為零，也只代表 `READY_TO_START_SUPERVISED_PILOT`；報告固定記錄
`operational_acceptance_status: NOT_CAPTURED` 與 `merge_eligible: false`。

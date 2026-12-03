# yolo11_inference：給 AI 協作者的專案規則

本檔補充使用者的全域設定，不取代它。系統全貌見工作區的 `docs/SYSTEM_SPEC.md` 與本 repo 的
`docs/architecture/MODULE_ARCHITECTURE_ZH_TW.md`。

## 1. 範圍：先把在用的路徑做穩，不擴充沒人用的

- **主路徑**：Cable1/A 的 YOLO 檢測（取像 → 判定步驟 → 存檔）、開線校正、模型補訓與新模型的交接、檢測發版。
  改動以這條路徑為優先。
- **凍結**：維持可用、會修 bug，但不加功能、不擴充。
  - 公司同步（`inspection_sync_*`，`config.example.yaml` 預設關閉）
  - 保存期限清理（`inspection_retention_cleanup_enabled` 預設關閉）
  - 融合模式（規格書 INS-PCB-07：停用）
  - LED 各站的設定與驗收集
- **將啟用、尚未完整（不急）**：PCBA1，包含異常偵測（anomalib）。anomalib 程式能跑，但門檻沒有用異常樣本驗證過
  （真實 NG 樣本目前只有幾張）。repo 裡的 PCBA1/B 模型包是用 YOLO split 訓練的，戳記沒有 `input_transform`，
  對站上每張相機畫面都打接近 1.0 分，不可啟用；推論端也還沒比對戳記的 `input_transform` 與實際餵給模型的格式。
  權重遺失已改為 ERROR（GAP-02），訓練端已拒絕部署不可用的結果（LIF-09）；仍缺版本化部署與驗收重播
  （規格書 INS-PCB-05、GAP-16、LIF-08、TBD-06）。改到這條路徑前，先確認相關缺口處理了沒有，不要在缺口上再疊新功能。
- **新功能動手前先回答**：誰會用？什麼時候開始用？答不出來就先問使用者，不要先做。

## 2. 完成定義：測試全綠不等於完成

回報「完成」前，下面四項都要做，回報裡附上指令與結果。做不到的項目要明寫「未驗證」和原因。

1. **靜態檢查**（和 CI 的 quality job 相同）
   - `python -m ruff check core app camera tools tests --select E9,F63,F7,F82,F811,B023`
   - `python tools/lint_ratchet.py`（見第 3 節）
2. **測試**：`python -m pytest -m "not gui"`；改到畫面時再跑 `python -m pytest -m gui`（Windows）。
3. **真的跑一次**，依改動的位置選：
   - **判定、推論、顏色、判定步驟**：用存過的影像重播。走實際模型與判定流程，不開相機、不寫正式結果：

     ```python
     import onnxruntime  # 必須在 Qt 之前 import，見 tests/conftest.py
     import cv2
     from core.detection_system import DetectionSystem

     system = DetectionSystem("config.yaml", initialize_camera=False)
     try:
         result = system.detect("Cable1", "A", "yolo", frame=cv2.imread(image_path), persist=False)
     finally:
         system.shutdown()
     ```

     重播幾張已知結果的 PASS 與 NG 影像（`Result/<日期>/<產品>/<區域>/<結果>/original/`），判定要和預期一致。
   - **畫面**：實際開視窗截圖確認。這台開發機的 Qt `offscreen` 平台沒有字型，截出來文字全空，不能當證據。
   - **相機、光源、開線校正**：需要站上的實機。開發機驗不到，回報時寫「未在站上驗證」。
   - **打包**：`build_exe.bat`（設 `CI=1`，否則腳本裡的 `pause` 會卡住）要看到 `verify_build.py` 的「結果: 通過」。
   - mock 和假的後端只能證明接線正確，不算「跑過」。
4. **版本文件**：在同一個變更裡記錄，不要留到切版。
   - `CHANGELOG.md` 的 `[Unreleased]` 加一條。
   - `docs/yolo_inference_RevisionNote.xlsx` 與 `_ZH_TW.xlsx` 各加一列，版本欄寫 `Unreleased`，兩版逐列對應
     （日期、版本、commit、run ID、數字、狀態碼必須一致）。同主題的小修正可以併入已開著的 Unreleased 列。
   - 驗證證據當下填：commit、CI run ID、測試數、Python／torch／環境、實際執行的結果。沒有的寫 `NOT RECORDED`，不要猜。
   - **升版**：會改到站上行為的 PR 合併進 main 後，當天切版。修正 → PATCH、新能力 → MINOR、不相容 → MAJOR
     （政策見修訂紀錄的 Project Overview）。改 `core/_version.py`（唯一的版本來源），把 CHANGELOG 與兩本 Excel 的
     Unreleased 改成版本號；Release Summary 一個版本只寫一列，細節留在 Engineering Log。只改文件、測試或 CI 的
     變更不升版，留在 Unreleased 等下一次切版。

由來：2026-10-19 到 12-01，訓練工作每次都靜默失敗，測試一直全綠。發版蓋掉站點曝光、部署後產線沒換模型、
開機校正量錯板子，也都是真的跑了才發現。版本文件從 2026-09-22 到 12-03 一列都沒記，切 2.0.0 時只能從 commit
和 PR 回頭拼湊，有些證據（環境、測試數）已經查不到。

## 3. 程式碼守則

CI 用 `tools/lint_ratchet.py` 守住下列規則：每個檔案、每條規則的違規數只能減少，不能增加。2026-12-02 既有的
468 筆記在 `tools/lint_baseline.json`，分批清掉。

| 規則 | 擋什麼 |
|---|---|
| `BLE001`、`S110`、`S112`、`E722` | 吞掉例外 |
| `C901`、`PLR0912`、`PLR0915` | 過大的函式（複雜度 > 10、分支 > 12、敘述 > 50） |
| `S105`、`S106`、`S107` | 寫死的密碼或 token（測試檔不算） |

- `# noqa` 繞不過它，工具刻意忽略 noqa。真的需要例外時，用 `--update` 提高基準線，並在 commit 訊息寫理由。
  修掉舊的違規後，也要用 `--update` 把降下來的數字鎖住，否則 CI 會提醒。
- **例外處理**：寫具體的例外型別。只有執行緒、子程序、外部呼叫的邊界可以接住所有例外，而且必須
  `logger.exception`（留下 traceback），並把失敗回報出去（Signal、狀態檔、回傳 ERROR）。只記 log 就繼續不算回報。
- **不可靜默降級**：模型、顏色模型、設定或硬體缺失時，要明確失敗，或在畫面上讓操作員看到。不可只寫一行
  warning，然後少做一項檢查照樣判定。規格書 GAP-02 就是這種寫法造成的：顏色模型遺失時檢查被關掉，重播時兩片
  顏色 NG 的板子變成 PASS（2026-12-02 改為 ERROR）。不要再新增同類寫法。
- **測試**：不可為了讓測試通過而刪除或放寬既有的斷言和預期值。修 bug 先寫一個會失敗的測試。改到既有測試時，
  回報裡逐一說明原因。
- **相依套件**：不新增 requirements 以外的套件，除非使用者同意。ML 套件（torch、onnxruntime、ultralytics 等）
  整組鎖定，只能一起升級。

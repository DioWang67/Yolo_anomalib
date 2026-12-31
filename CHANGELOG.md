# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [2.8.4] - 2026-12-31

PATCH on 2.8.3, cut the day #138 merged. Retraining no longer depends on the
inspection program staying open. Can be updated with or without Yolo11_auto_train
0.10.2, which clears the lock of a deployment that was killed. The inspection itself
is unchanged.

### Fixed
- Retraining no longer stops without a word when nobody reads its output. The output
  came back through a pipe that the progress page read. Opening that page again,
  switching the language or closing its window took the reader away, and training
  stopped once the pipe was full, while the page still said it was running. Closing the
  inspection program ended the job with `[Errno 22] Invalid argument`. The output now
  goes straight to `worker.log` in the job's folder, for a first start, a resumed job
  and a new model alike. A resumed job is added below the earlier run.
- The training tool opened from the engineering console no longer depends on the
  inspection program either. Its output is `training_tool_<date>_<time>.log` in the
  station's logs. The button and the reason it shows after a failed start are unchanged.

### Changed
- When a version switch or a settings edit meets the deployment lock, the message is in
  Chinese and says since when the deployment runs, what to do if none is running, and
  where the lock is. Training writes the start time from 0.10.2 on; without
  it the message says that the model is being deployed or switched.

## [2.8.3] - 2026-12-30

PATCH on 2.8.2, cut the day #136 merged. The deployment gate of a retrain judges
with the colour the line runs. Update together with Yolo11_auto_train 0.10.1, which
passes the new option; with an older one the gate behaves as before. The inspection
itself is unchanged.

### Fixed
- The deployment gate of a retrain (gate 5) can judge with the colour the line runs.
  `python -m app.acceptance.headless` takes `--inspection-releases-root`; with it the
  colour baseline and the colour revisions come from the active inspection release
  instead of the model folder. On the 250 Cable1/A acceptance images the line's own
  model, 1.0.6, was blocked with 51 false rejects and 43 regressions; it now passes
  with 2 and 0. The older 1.0.5 is still blocked (12 and 10). The log and the report
  name the colour that was used. A release with the colour check off is judged without
  it, and one that pins only a colour revision keeps that revision. Training 0.10.1 passes the option; without it, and
  for a product without a release, the gate behaves as before.
- The gate stops, with the reason, when the active release cannot be verified, or when
  the line switched its colour check on or off after the retrain was submitted. The
  model folder's colour never stands in.
- The check that deployment repeats before publishing
  (`python -m app.acceptance.color_revision_contract`) also stops when the line changed
  release after the gate.

## [2.8.2] - 2026-12-30

PATCH on 2.8.1, cut the day #134 merged. The acceptance app tests the setup the
line runs. The inspection itself gives the same verdicts as before.

### Fixed
- The acceptance app tests what the line runs. Its default entry was named
  目前正式設定 but read the model folder, whose colour baseline and settings can
  differ from the active inspection release. On the 250 Cable1/A acceptance images
  it reported 51 false rejects where the line makes 2. The default now takes the
  model, settings and colour from the active release and names it
  (產線目前使用：inspection-v1.0.10). The model folder stays available as a second
  entry, for a model that is deployed but not live. A stored colour setup is now
  tested with the line's model and settings. A release that cannot be read stops the
  run; nothing stands in for it. Products without a release are tested as before.
- A release that switches the colour check off is tested without it, as on the line.
  The acceptance app used to force the check on whenever a release carried a baseline.
  The quick check of a DRAFT release (驗收選取版本) still does.
- Acceptance runs give a pinned config the station's own fields back (colour sampling,
  colour decision tuning, exposure), as the line does when it loads a release. This
  covers the default entry, older models in the combination test and the quick check of
  a DRAFT release. The retrain gate and the colour baseline rebuild are unchanged.
- The combination test lists the line's model and colour first, marked 產線使用中, so
  the report compares the others with them. A model that is deployed but not live
  says so, and is no longer ticked by default. If the line changed release while the
  window was open, the first press updates the lists instead of running the old one.
  If the release cannot be read, the reason is shown and the other setups stay usable.
- A release made from a model that is deployed but not live pins that model's snapshot.
  It used to pin `config.yaml`, and saving a calibration then made the release unloadable.

## [2.8.1] - 2026-12-30

PATCH on 2.8.0, cut the day #132 merged. An LED too many and an incomplete
position setting no longer pass. Cable1/A gets the same verdicts as before. A
product with the position check on now needs a usable standard box for every part.

### Fixed
- LED A to D fail a board with an extra LED of the right colour. Their settings
  named no pipeline, and the default one has no count check, so ten LEDs where
  nine are expected passed. They now run the colour check and a strict count
  check, like the other products. The strict-count switch on the parameters page,
  which did nothing for these areas, takes effect with it. A test requires a
  strict count check in every YOLO product in the repository. LED images were not
  available, so a good board on which the model marks one LED twice would now
  fail: try good boards before putting an LED area to use.
- An enabled position check fails the board when an expected part has no usable
  standard box, or a repeated part has fewer than it has copies. A box without
  coordinates does not count. The position was never compared, yet the board
  passed. The reason names the parts (位置檢測缺少標準框), and no copy of them is
  called shifted or extra. Box names have to match the part names exactly. PCBA1/A
  and PCBA1/B, the products with the check enabled, have all their boxes.
- `production_readiness_check` applies the same rule. One box used to be enough
  for any number of equal parts.
- A board that fails because the position settings are unreadable or incomplete
  reads 無法判定 and asks the operator to call engineering (請通知工程人員檢查設定).
  It used to ask for a new picture, which cannot help. Chinese screen only; the
  English one keeps its general instruction, and so does fusion.

## [2.8.0] - 2026-12-29

MINOR on 2.7.0, cut the day #130 merged. The 訓練工具 button shows whether the
training tool is opening, open or failed. Update together with Yolo11_auto_train
0.10.0, which reports its window; with an older one the button only becomes
usable again after 60 seconds.

### Changed
- The 訓練工具 button on the engineering page shows what happens after it is
  pressed. The training tool needs 9 to 13 seconds to open and the button used to
  show nothing, so people pressed it again and opened several. Now it is grey and
  reads 開啟中…約 10 秒 while the tool starts, then 訓練工具（已開啟）; pressing
  it again brings that window to the front instead of opening another one. If the
  tool does not open, a window gives the launcher's reason without blocking the
  inspection; it used to go to the log only. Needs Yolo11_auto_train 0.10.0,
  which reports its window. With 0.9.0 and older the button becomes usable again
  after 60 seconds.

### Fixed
- Chinese Windows messages from the training tool are readable in its log lines
  and in the new failure window. The tool wrote them in the system's code page
  and they were read as UTF-8.

## [2.7.0] - 2026-12-29

MINOR on 2.6.0, cut the day #128 merged. Every new inspection record names the
inspection release that judged it, the database maintenance commands stop when
they are pointed at the wrong folder, and a check that did not run no longer
passes the board. Yolo11_auto_train stays at 0.9.0. The database schema stays at
version 3 and its new column is added without an automatic backup: back the
station's database up by hand before updating.

### Added
- Every stored inspection names the inspection release that judged it: in the
  record's JSON (`model_info.inspection_release_id` and
  `inspection_release_version`), in the database
  (`inspections.inspection_release`), on the history page and in the Excel detail
  sheet as 檢測發版. A board judged with no active release shows 未發版. Older
  records show 未記錄 and are not filled in. The release is noted when the model
  judges the board, not when the result is saved, so activating another release
  in between does not change it. The database schema stays at version 3: 2.6.0
  still opens the database and writes to it. The value is not sent to the company
  server.

### Fixed
- `maintain_inspection_data`, `restore_inspection_database` and
  `rebuild_inspection_database` stop with exit code 2 when `--result-root` names
  a folder without a database, or the folder the old manuals named, and print
  where the station's database is. Cleanup and rebuild now say which database
  they worked on. The
  manuals told engineers to pass `--result-root Result`, which since the move to
  the workspace layout meant `yolo11_inference/Result`: a restore or rebuild
  created a new database there and reported success, and the station's database
  was not touched. The option is gone from all 20 places in the documents, and two
  backup paths in the engineering manual now point at the real folder.
- Excel export from the history page: the detail sheet uses the column widths it
  was designed with and keeps its header row in view. Both were set after the
  first row had been written, which this kind of sheet ignores.
- A check that did not run no longer passes the board:
  - a backend result without a verdict, or with one the application does not
    know, is an inference error (it used to become PASS);
  - an anomaly score that is missing, not a number, NaN or infinite is an
    inference error (it used to count as not anomalous);
  - fusion without its anomaly model is an inference error (it used to answer
    with YOLO alone), and fusion keeps the outcome of the position check;
  - position settings that cannot be read fail the board and the reason is shown
    (they used to count as position check switched off).

  Verdicts of products that run normally do not change: 295 stored Cable1/A
  frames give the same result as 2.6.0 in every compared field.

## [2.6.0] - 2026-12-29

MINOR on 2.5.0, cut the day #126 merged. Confirmed cases are checked for missing
or extra boxes before they train, and the review page has a button for a bad
board the AI judged correctly. Update together with Yolo11_auto_train 0.9.0,
which asks about the difference; 0.8.0 does not show the draft boxes in LabelImg
and does not take the saved labels. The operator handoff stays at schema 7. Also
carries the 12-24 dependency pins (#109, #111, #112, #118), the `.gemini` removal
(#124) and the PatchCore correction (#125).

### Added
- Confirmed cases whose boxes do not match the product no longer go straight to
  training. "確認 NG" says the board is bad, not that every part has a box: in
  a replay of 120 frames from 32 boards the model had not been trained on, 41
  drafts missed a box, had one too many or a wrong class, and the export would
  have trained on each of them as it was. (The replay confirmed all 120. On the
  page 35 of them can take this path, 4 of them with a wrong draft: 72 failed
  the color check, which feeds colors only, and the model passed 13.)
  The export now compares the saved boxes
  with the product's `expected_items` (as recorded with that inspection) and
  sends a case that differs to the annotation tool
  (`label_counts_differ_from_product`). The review list shows it under 需要補標
  with 框數和產品設定不同. The other 79 drafts take the same path as before,
  with identical labels.
- The pending manifest carries `expected_class_counts_json`, so the training
  project compares the saved label with the same setting. Products without
  `expected_items` are handled as before, and the submission message says how
  many images were not checked, whether they train directly or are labelled
  first.
- Submitting a 確認 NG case again whose label a person already corrected keeps
  that label; its saved detections still miss the box and are not asked about
  again. A case saved as 要修正 is still withdrawn and labelled again when it is
  submitted again, as before; the earlier label is kept in
  `.operator_handoff/superseded_ready`.

  Needs Yolo11_auto_train with the matching change for the question after
  annotation; an older one ignores the new column.

- The review page has a button for a bad board that the AI judged correctly:
  確認 NG (N). Such a case trains directly if every part is boxed and is
  annotated first if not. Since the page was reduced to PASS / FAIL / 略過 it
  could only be skipped or saved as an error of the AI. A board that also failed
  the color check goes to color calibration only, as before. The button is grey
  where the AI passed the board or boxed nothing, and says why. The case is saved
  as `fail` + `confirmed_ng` without a `failure_category`; every other `fail`
  still needs one.

### Changed
- FAIL on the review page is now 要修正 (AI 判錯，或框不對), and its reason has to
  be chosen. It used to start at 誤判／過殺, so pressing FAIL and saving recorded
  a bad board as good and sent it to annotation; that happened to all 5 images of
  the trial on 2026-12-28. The reason of the previous image is no longer carried
  over to the next one either. The text below the reason says in plain words what
  happens to the image; it used to list internal codes.
- Dependency pins from Dependabot, merged 2026-12-24 with no code change:
  - flatbuffers 25.12.19 → 26.12.11 (#111). A dependency of onnxruntime, used
    only by its quantization and ORT-format tools; inference does not import it.
  - tifffile 2025.12.20 → 2026.3.3 (#112). A dependency of anomalib and
    scikit-image for TIFF files; the station reads no TIFF.
  - requirements-dev: the wheel lower bound moves from 0.40.0 to 0.48.0 (#109).

  The station environment is not rebuilt; the new pins reach it when
  `yolo_infer_py311` is rebuilt from the lockfile.
- `.github/dependabot.yml`: pip version updates are off
  (`open-pull-requests-limit: 0`); security updates still open PRs. numpy is
  pinned at 1.26.4 with the ML stack, and the weekly group kept asking for
  packages that need numpy 2, so it could never install (#108: imagecodecs in a
  54-package group; #110: pandas 3; both closed). Regular upgrades move with
  the numpy 2 / ML-stack upgrade.

### Fixed
- The review page no longer calls a board a color failure because of a box the
  inspection had dropped. When the duplicate filter removes a box, the
  inspection passes the board's colors again but keeps the failed item as
  evidence; the page counted that item, so such a board could only be sent to
  color calibration, with a box nobody uses any more. `has_color_failure` now
  follows the recorded verdict and reads the items only where there is none. In
  the replay this was 15 frames, now offered as an ordinary NG. The inspection
  itself does not change.
- A retraining job paused at the labels can be resumed as often as needed from
  the same progress page; 開啟／繼續補標 used to stay grey after the first time.
  A stop requested before the resume no longer blocks 安全停止補訓 either.
- The 模型補訓 page shows how many images still need labels when a job stopped
  there. It said 標註完成 and reported the training as failed.

### Documentation
- Correct the earlier Cable1/A PatchCore result (AUROC 0.983-0.987, "separates
  the boards"). Those tests were split by image, with the same boards in
  training and test, so the model was largely recognising boards it had not
  seen. An offline check on 2026-12-28 with the same setup (whole frame,
  resnet18 layer2+layer3) gives 0.94-0.97 for swapped wires against good boards
  it was trained on, but a mean of 0.75 against good boards it was not (four
  boards held out in turn, 0.43-1.00). The entries that quote it are marked,
  and both RevisionNotes carry a correction row; the evidence recorded at the
  time is left as it was. No such model is deployed and no code changes.

### Removed
- `.gemini/`: six AI-written review and documentation reports from 2026-01-07.
  Nothing links to them and they describe the code as it was then; the current
  references are `docs/` and `CLAUDE.md`. They stay in git history (`44eea10`).

## [2.5.0] - 2026-12-24

MINOR on 2.4.0, cut the day #116 merged; it also carries the go-live checklist
docs (#115). Engineering-page parameters now take effect where the screen says
they do (GAP-07 and the release override behind it). Inference only;
Yolo11_auto_train stays 0.8.0 and the operator handoff (schema 7) is unchanged.

### Added
- Rule edits on a product with an active inspection release become a DRAFT
  release candidate (`core/services/parameter_release_candidate.py`): the edit
  is applied to the snapshot the line runs, saved once as a content-named
  snapshot under `models/<P>/<A>/yolo/versions/params/`, and bound into a DRAFT
  that differs from the active release only in the YOLO config. It reaches the
  line only through combination acceptance and activation, and a rollback
  restores the previous parameters. The same edit twice reuses the DRAFT; an
  edit that changes nothing creates nothing; a snapshot whose weights are not
  the release's model is refused.
- `core/services/model_parameter_service.py`: one place that reads what the
  line runs (release snapshot plus station-local fields, or the live
  `config.yaml`) and saves an edit where it takes effect. A release that fails
  verification stops the dialog instead of falling back to the live file.
- Retrain candidates compare their rules with the line's
  (`core/services/rules_diff.py`, `CandidateResult.rules_drift`). A retrain
  carries the rules of the moment it was submitted; when they no longer match,
  the candidate's reason, step 4 of 模型補訓 and a confirmation before going
  live name the rules it would change (including whether position checking is
  on), instead of reverting them silently. Going live from 模型補訓 compares
  again with the rules the line runs at that moment, and is refused when they
  cannot be read. Rules that cannot be read make the candidate unavailable
  rather than "no difference".
- `tools/production_readiness_check.py --station-data`: a product with an
  active release is checked against the release it runs (default: discovered
  from `--config`). `run_readiness_checks(station_data_dir=...)` keeps reading
  the live file when the argument is omitted (`tools/pcba_pilot.py`).

### Changed
- 編輯目前檢測參數 shows the values the line runs. With an active release it
  names the release and its ID, saves saving/output settings to the live config
  at once, turns other rules into a candidate, and locks model weights, colour
  model, colour checker and input size (they follow the release's components);
  an Anomalib scope with an active release is read-only. Under a release the
  colour model field names the release's colour component (what the line
  uses), not the snapshot's path. When a candidate is built but the
  saving/output settings cannot be written (for example a deploy lock), both
  outcomes are reported; a reload failure after a save is reported as such and
  logged with its traceback. Only fields the user
  changed are saved (position and duplicate-filter settings as whole groups),
  so an unchanged save writes nothing. The inference timeout field is removed:
  the YOLO path never used it (GAP-08).
- Model config fields are classified in one list (`core/model_config_fields.py`)
  that the runtime merge and the readiness check share; a test fails when a
  schema field is in no group.

### Fixed
- GAP-07: `fail_on_unexpected`, `save_original`, `save_processed`,
  `save_annotated`, `save_crops`, `save_fail_only`, `jpeg_quality`,
  `png_compression` and `max_crops_per_frame` in a model config are now merged
  at runtime. Cable1/A and PCBA1/A/B already held the global defaults, so their
  saving and verdicts do not change; LED A–D (frozen) start honouring their
  config: FAIL images only, no crops or processed images, JPEG 90.
- The dialog no longer tells an engineer that "the next inspection will use the
  new values" for a product whose release overrides them (Cable1/A showed
  `report_only` while the line ran `suppress`).

### Documentation
- `docs/operations/PRODUCTION_GO_LIVE_CHECKLIST.md`: new part one, the go-live
  order once the station environment (camera, lighting, fixture, product list)
  is final. Thirteen steps in dependency order (steps 0–12): freeze and record
  the environment, including the camera settings the code never sets (white
  balance, Gamma, GainAuto); camera checks; target brightness per product on the
  Golden Sample; auto-trigger calibration; capture the acceptance set; replay it
  before deciding to retrain; rebuild colour baselines; position; combination
  acceptance and a TESTED release activated as 完整上線; Golden Sample and
  color_preflight references after activation; archive pre-go-live data; a
  one-shift dry run where every FAIL is explained; rollback drill and sign-off.
  Each step names its tool, what to record and its pass condition. A redo table
  maps each later change (lighting, fixture, model, packages) to the step to
  restart from, and two known limits are stated: a retrain's rules are fixed at
  submission, and model-level save switches and `fail_on_unexpected` do not take
  effect (GAP-07). The 2026-05 PCBA pilot content becomes part two, unchanged
  except that the two GAP-07 items now say so. Docs only.
- `docs/manuals/ENGINEERING_MANUAL.md`: two sections were numbered 7.4; "a
  retrain replaces the model, the rules stay" is now §7.5 (and the §9 message
  that points to it). §16 points to the new go-live order.

## [2.4.0] - 2026-12-23

MINOR on 2.3.0, cut the day #113 merged; it also carries the 12-23 dependency
security bumps (#107). A retrain now replaces the detector and keeps the inspection rules the line
runs, so products other than Cable1 (products made with 新模型) can be retrained
(GAP-20, GAP-21). The operator handoff moves to schema 7; it needs
Yolo11_auto_train 0.8.0 and both sides must be updated together: either side
alone refuses the other's jobs.

### Added
- `core/services/production_rules.py`: `resolve_production_rules` returns the
  rules the line runs for a product/area — the active inspection release's
  YOLO config snapshot with the station-local fields restored from the live
  `config.yaml` (the composition `ModelManager` does), or the live
  `config.yaml` when no release is active — fingerprinted by `rules_sha256`
  (sha256 of key-sorted JSON; both repos test the same fixed vector). A
  release that fails its own verification raises; there is no fallback. The
  rules pass through JSON before they are fingerprinted, so an integer key
  hashes the same on both sides; a config that is not valid YAML or holds a
  value JSON cannot carry (an unquoted date) raises ValueError, which the
  review dialog already reports instead of closing the app.
- Operator handoff schema 7: `tools/export_review_dataset.py`, and
  `submit_new_model_job` for an existing product, put
  `station_rules = {source, sha256, config}` on every target the station
  already runs. Portable packages accept schema 7 and carry it unchanged.
- After a new product's approved deploy, the 新模型 page writes
  `position_config: {<product>: {<area>: {enabled: false}}}` into its config,
  at the same moment as the capture brightness, for every new product
  (camera or picked images), once, in an engineering session; an existing
  position setting is never overwritten, and a failure is shown on the page.
  Without it the product's first retrain was refused (GAP-20).
- Verification: tests written first and seen to fail; inference non-GUI 2686 passed, 7
  skipped (after the final-review fixes), GUI 263 passed; ruff (CI selection) and lint ratchet (468) clean.
  Sandbox runs with the real launcher: S1 — a new product RulesDemo/A made
  from station PCBA1/B photos, approved and deployed 1.0.0, position written
  off, then retrained on a schema-7 handoff (rules from `live_config`) with no
  sandbox class-list edit, the pipeline YAML edited mid-run: deployed 1.0.1,
  Gate 5 passed, only `weights` changed. S2 — Cable1/A under release
  inspection-v1.0.10: rules from the release (cross-class `suppress`); the
  retrain reached deploy and Gate 5 replayed on those rules (every rule equal
  to production), then refused 1 OK sample the new model called
  COLOR_MISMATCH (fp 1, regression 1): station config and colour baseline
  unchanged. A successful Cable1 publish was not reached.

### Security
- Dependency pins move to fix the open Dependabot alerts (a2038bd):
  - Pillow 12.3.0 → 13.0.0, in `pyproject.toml` and `requirements.txt`. This
    clears the critical and high advisories.
  - filelock 3.32.7 → 4.7.0.
  - fsspec 2025.12.0 → 2026.9.0.
  - aiohttp 3.14.3 → 3.14.5, together with yarl 1.22.0 → 1.25.1. aiohttp 3.14.4
    and later need yarl ≥ 1.25.1; Dependabot's #62 bumped aiohttp alone and could
    not install.

  The lockfile was recompiled on Windows with pip-tools 7.6.2, with `-P` for
  these five only; no other pin moved. certifi 2026.1.4 → 2026.10.18 came in
  #74. PIL is used only by `tools/dataset_preparation.py` and
  `tools/export_review_dataset.py`; the inspection path reads frames with OpenCV.
- **Verified in an overlay of the station env `yolo_infer_py311`.** Only these
  five packages were replaced (py3.11.17, torch 2.13.0+cpu), and `pip check` is
  clean. Results match the unmodified env:
  - Non-GUI tests: 2664 passed, 10 skipped.
  - GUI tests: 261 passed.
  - Cable1/A acceptance replay (snapshot `20260813T164945+0800-baseline-v1.0.6`,
    v1.0.6 ONNX, 250 samples): identical sample by sample, with 0 differences in
    verdict, reasons, colour status or colour details. Both envs score tp 77,
    fp 51, fn 0, tn 122.
- The running station is unchanged. It takes these fixes when
  `yolo_infer_py311` is rebuilt from the lockfile.

### Changed
- Dependabot: ruff and mypy join the ignore list. The lint ratchet baseline is
  counted with ruff 0.14.10 and refuses any other version; #99 moved ruff to
  0.17.8, and the quality job stopped before any test ran. The Python group now
  takes minor and patch updates only, so a major arrives as its own PR.
- Closed #67 (superseded) and #99. Merged #66 (actions/setup-python 7.1.0) and
  #74.

### Documentation
- Engineering manual §5.3 (a new product's position check is written off; no
  new classes), new §7.4 (a retrain keeps the line's rules) and a §9 message
  row (`站上已有這個產品的設定，但這份補訓沒有帶產線規則`); module architecture
  (EN, ZH_TW) lists `production_rules`.
- Records Yolo11_auto_train's fix of the retrain order (training #59, 0.7.1 on
  merge). A 模型補訓 job now deploys last, after the smoke inference, QC summary
  and report, so a failure before it leaves the station untouched. The job's
  last state follows the station: it shows 部署完成 only when the station's
  manifest records this job, and a stop that arrives while files are written
  ends as 部署完成 with a note. Engineering manual §9 (states, stop behaviour,
  the two new messages) and operator manual §11 (stop while writing) are
  updated. No inference code changes.

## [2.3.0] - 2026-12-22

MINOR on 2.2.2, cut the day #104 merged. 新模型 no longer deploys a new
product's model by itself: the job stops at 等待同意部署, the page shows the
metrics against their thresholds, the weakest class, the evaluated weights and
how many original photos the verdict rests on, and 同意部署 (PIN) deploys
exactly those weights. 用相機拍 and step 2 ask for photos of different boards.
Needs Yolo11_auto_train 0.7.0 (#56, cut in #57); either side alone leaves jobs
in a state the other cannot read. Retraining is unchanged. The README (adding
a new product), operator manual §11 (等待同意部署 and 不部署 in the progress
list) and the module architecture (EN and ZH_TW) now include the approval step.

### Added
- 新模型 no longer deploys on its own. Training and evaluation run as before,
  and the full report is written; when the evaluation passes, the job stops
  at 等待同意部署 (training side: Yolo11_auto_train 0.7.0). The page shows
  that it can be deployed, each metric against its threshold, the weakest
  class (lowest recall), and the evaluated weights with their sha256 prefix;
  查看完整報告 opens the training report in the app. 同意部署 (PIN) records
  which weights were approved in `control.json` (`approve_deploy`,
  `approved_weight_sha256`) and starts the worker again, which deploys
  exactly those weights without retraining; 不部署 (`decline_deploy`) changes
  nothing and the job reads as 不部署. A failed evaluation reads as before.
  `app/gui/new_model_page.py`, `app/gui/deploy_approval_view.py`,
  `app/gui/report_viewer_dialog.py`, `tools/operator_job_control.py`
  (`request_deploy_decision`), `app/gui/model_update_status_dialog.py`
  (states `awaiting_approval`, `declined`). Retraining is unchanged.
- The approval summary says how many original photos the verdict rests on
  (評估用了 10 張原圖（含增強共 99 張）；原圖拍自幾片板子，系統無法確認), from
  the candidate's `evaluated_originals` / `evaluated_images` (Yolo11_auto_train
  0.7.0), and says 評估用的原圖數沒有記錄 when they are missing. Augmented
  copies stay in their original's split and are not separate evidence: the
  12-21 TrialPCB sandbox run reported test=99 from 10 photos.
  `app/gui/deploy_approval_view.py`.

### Changed
- Where the photos come from is said before they exist. 用相機拍's hint is now
  a blue box above the shutter instead of grey small print, and says what to
  do with too few boards and why it matters: 最好每張換一片板子；板子不夠時，
  同一片要拿起來重新放再拍，不要原地連拍；同一片拍太多張，報告的分數會比上線後
  實際的好. Step 2 of 新模型 gains the same point for picked images
  (圖片最好來自不同的板子…). The split keeps each photo's augmentations
  together but cannot tell two photos of one board apart, so nothing else
  can catch this. Wording only; nothing is blocked or counted.
  `app/gui/camera_capture_dialog.py`, `app/gui/new_model_page.py`.

## [2.2.2] - 2026-12-21

PATCH on 2.2.1, cut the day #102 merged. 光源校正 starts a product that has
no target brightness at the station's validated target (46 ± 1) instead of
128 ± 4. Also recorded: the test suite no longer touches the station camera
(#100), and training 0.6.4 marks a model-update job its worker cannot take as
failed instead of leaving it queued (#101, docs only on this side). No other
station behaviour changed.

### Fixed
- The test suite no longer touches the station camera. The 24 tests of
  `TestDetectionSystemIntegration` (`tests/test_detection_system.py`) built
  `DetectionSystem` with the camera on and then replaced it with a mock, so on
  the station PC each of them went through the real SDK: enumerate, and with
  the camera free, open it with exclusive access and push the mock config's
  values (exposure 1 µs, gain 1) before the test swapped it out. A suite run
  held the camera the inspection GUI needed (seen 2026-12-18). The setup now
  passes `initialize_camera=False`, and `tests/conftest.py` forces
  `YOLO11_CAMERA_MOCK=1` for every test (subprocesses inherit it) and refuses
  to run if the real SDK was loaded before it could. Tests only; no station
  behaviour changed.
- A model-update job (模型補訓 or 新模型) whose training worker stops before
  taking it now shows as 失敗 with the reason, instead of 等待處理 forever:
  an unreadable handoff, a failed training runtime check, or a training window
  that exits (or crashes) first. Fixed on the training side
  (Yolo11_auto_train 0.6.4); no inference code changed. The engineering manual
  §9 lists the three messages and what to do.
- 光源校正 opened at a target of 128 ± 4 for a product with no target
  brightness, far from the station's only validated target (Cable1/A's line
  start, 46 ± 1). This is the window 開線校正's 設定目標亮度 opens for such a
  product (LED, PCBA1, a new product without camera photos), so 自動校正 at the
  default would have set its first target on an overexposed board. It now
  starts at 46 ± 1, the same value 用相機拍 starts a new product at
  (`core/services/station_capture.py`), and a note in the window says where
  the value comes from and that Record or Auto Calibrate saves it. A product
  with a saved target is unchanged: its own target, and ± 4 when its config has
  no tolerance, the band the line start then uses.
  `app/gui/calibration_dialog.py`.
- `tools/system_check/README.md`'s example command used the `yolo_anomalib`
  environment, which was removed from the station on 2026-12-21; it now uses
  `yolo_infer_py311`.

## [2.2.1] - 2026-12-18

PATCH on 2.2.0, cut the day #97 merged. 開線校正's auto-calibration (and
光源校正's 自動校正) now measures each step at the exposure it just set; it
used to judge some steps on the previous step's frame and could stop outside
its band. No other station behaviour changed.

### Fixed
- 開線校正's auto-calibration (and 光源校正's 自動校正, the same loop) judged a
  step on a frame still exposed at the previous step's setting. After each
  exposure change it slept 0.2 s and dropped one frame, without clearing the
  SDK buffer; the camera free-runs, so the frames already exposing when the
  value changed arrived afterwards. Measured on the station camera: the
  measurement was stale in 5 of 12 switches. Run 5 times from 51170 us to
  Cable1/A's target 46 ± 1 on the same board, the loop took 4-10 steps,
  swung as low as luma 29, landed anywhere between 18861 and 20741 us, and
  once stopped reporting 45.7 while the camera then gave 43.4, outside the
  band. It now settles as inspection does (delay, buffer clear, three dropped
  frames): 4 steps every time, 20386-20503 us, reported and actual within 0.2
  (`core/services/calibration_session.py`).

### Changed
- The settle after an exposure change lives in one place,
  `core/services/camera_settle.py`, used by inspection, the line start and
  用相機拍; inspection and 用相機拍 behave as before.

## [2.2.0] - 2026-12-18

MINOR on 2.1.3, cut the day #95 merged. 新模型 can take a new product's photos
with the station camera, at the brightness its line start will calibrate to;
the target is written into the product's config when it deploys. The page
sits behind the engineering PIN; operators do not see it, and nothing it does
is inspected or counted.

### Added
- 新模型 can take its photos with the station camera (用相機拍), next to picking
  them from disk. A window shows the live view, the target brightness, a
  shutter (also the Space key) and the brightness readout; each photo goes
  into the draft job and is also kept in
  `station_data/captures/<product>/<area>/<date>/` with a record of the
  target, exposure, gain and brightness it was taken at. Nothing is inspected
  or written to Result, the inspection history or the shift counts. The
  engineer takes the photos; the page is behind the engineering PIN.
  - Photos are taken at the brightness the product will be inspected at.
    開線校正 drives the exposure to a product's target brightness at every line
    start, and a new product used to get its target only at its first line
    start, after its photos were taken: at the 51170 us station default the
    Cable1 board read luma 110 and clipped 17%, against Cable1/A's target of
    46. The window now asks for the target first (46 ± 1 by default, as
    Cable1/A; an existing product's own target, or the draft's earlier one, is
    fixed), 自動調整曝光 drives the exposure there on the board in the fixture
    with the line start's controller, and the shutter opens only after that.
    The draft records the target; once the new product is deployed, the page
    writes the target, band, exposure and gain into its config (only into a
    config without a target), so its first line start calibrates to the same
    brightness instead of holding the line.
  - Over 8% clipped pixels or a mean brightness under 20 shows a warning; the
    full-resolution Cable1/A PASS originals since 11-30 clip 2.1-2.2% at ~46.
    It warns and does not block.
  - Closing the window puts the camera back at the exposure and gain it had,
    so the next inspection finds the camera as it left it.

### Fixed
- 新模型 step 1 shows a reopened draft's own product, area and classes, and
  says how to change them (discard the job in step 2). It used to keep the
  form's defaults (現有產品 · Cable1 · A), all greyed out, with the draft's real
  product only in a grey caption; in the 2026-12-18 station trial the engineer
  could not tell why nothing in step 1 could be edited.

## [2.1.3] - 2026-12-18

PATCH on 2.1.2, cut the day #93 merged. The first inspection after the
camera's exposure or gain changes now sees a frame at the new setting; it used
to be judged on one still exposed at the old setting. Also records three
training fixes (Yolo11_auto_train 0.6.1 to 0.6.3); no other station code
changed.

### Fixed
- The first inspection after the camera's exposure or gain changed (switching
  to a product with other camera settings without a 開線校正 in between) was
  judged on a frame still exposed at the old setting. After applying new
  settings the station slept 0.1 s and cleared the SDK buffer, and took the
  clear as enough; but the camera free-runs, and frames already exposing when
  the value changed arrive after the clear. Measured on the station camera
  (51170 <-> 21453 us, 12 switches): the next frame was at the old exposure
  12/12, the one after it 11/12, the third 0/12. Three frames are now dropped
  after every settings change, clear or no clear; with the fix the first frame
  was at the new exposure 12/12. This costs about 0.2 s on the first inspection
  after a change and nothing otherwise (`core/detection_system.py`).

### Changed
- The RevisionNote records the seeded anomalib training in Yolo11_auto_train
  (PR #41, `2085bdc`). Two trainings of the Cable1/A PatchCore on identical
  images used to give different models: replayed through the station path,
  scores moved by about 0.14 and 13 of 149 verdicts flipped at the 0.5
  threshold. Seeded, two trainings give the same model and identical scores.
  The seeded session-held-out evaluation of the 12-01 frames flags 1 of 30
  unseen normal frames, and only one post-calibration day exists, so the
  validation row stays BLOCKED. No station code changed.
- The RevisionNote records two training fixes found by running autotrain for
  real in the current training env (Yolo11_auto_train PR #46, `07938b1`,
  `33cfdf4`). A label box flush with the image edge, written with six
  decimals, landed a hair outside the image and failed the whole YOLO
  augmentation step, which operator retraining also runs. It was latent: the
  only such boxes in real data are in golden v1, which is never augmented.
  And a failed autotrain cycle went silent, exiting 0 on every later run. Two
  Validation Evidence rows (PASS): a public-dataset sandbox where a correct
  batch became a promotion candidate and a mislabelled one was rejected, and
  a Cable1/A copy with shipped settings that completed and was rejected by
  golden, as expected for a retrain on the champion's own data. No station
  code changed.
- The RevisionNote records a training fix found by importing a new product
  through 新模型 in a sandbox (Yolo11_auto_train PR #49, `a07e51c`). Since the
  2026-10-19 pin, ultralytics saved every station training run under
  `runs/detect/runs/<product>/<area>` while evaluation and deploy searched
  `runs/<product>/<area>`: a new product failed at evaluation, and a Cable1/A
  retrain would have deployed the July run of the current v1.0.6 as the new
  model with no error. No retrain had run on this machine since 10-19. One
  Validation Evidence row (PASS): the new product deployed and replayed through
  the station path. No station code changed.

## [2.1.2] - 2026-12-04

PATCH on 2.1.1, cut the day #86 merged. 模型補訓 step 1's main button reads
開啟資料複核 again instead of showing as a blank box. The page sits behind the
engineering PIN; operators do not see it.

### Fixed
- 模型補訓 step 1's main button (開啟資料複核) had no text: the page labelled
  every other button on a language switch but never this one, so since the
  11-30 redesign it showed as a blank blue box. Found while updating the
  station screenshots on 2026-12-04. A test now fails if any button on the
  page is left without a label (`app/gui/retraining_flow_page.py`).

## [2.1.1] - 2026-12-04

PATCH on 2.1.0, cut the day #84 merged. The top bar chooses the product and
then the model type in two selectors, as the operator asked, instead of 2.1.0's
one entry per product and type. No new capability. The engineer tried the PR
on the station before merging (PR code against the station's models) and
accepted it; it has not been used in production yet.

### Changed
- The top bar picks the product and the model type in two selectors, side by
  side (產品, 模型), instead of one entry per product and type. 2.1.0 listed
  `PCBA1 · B · YOLO`, `· Anomalib` and `· 混合` as three products, so every
  type a product gained lengthened the product list; the operator asked for
  「選產品：選模型」. The product selector lists each product/area once; the
  model selector lists the chosen one's types, YOLO first, and is shown greyed
  out when there is only one. Choosing a product in the top bar starts it on
  YOLO rather than the type the previous product ran. The engineering console's
  model combo stays and is mirrored; the selection still goes through the same
  atomic switch (`app/gui/panels/top_bar.py`). Both manuals describe it.
- The remaining docs are checked against 2.1.1. MODULE_ARCHITECTURE (both
  editions) names the model selector in the station screen row and says a
  product with no target brightness is held until an engineer sets one;
  MISJUDGE_TRIAGE_SOP points the 設定目標亮度（需 PIN） button at its existing
  target-recording steps. Neither said anything wrong; both left the 2.1.0
  hold out.

## [2.1.0] - 2026-12-04

MINOR on 2.0.2, cut the day #82 merged. Two operator-facing capabilities: the
top bar's product selector picks the model type, and a product with no target
brightness waits at line start for an engineer to set one. Nothing that ran
under 2.0.2 is refused, but LED and PCBA1 have no target today, so their first
camera inspection after this release needs an engineer. The set-target path
was walked through on the station on 2026-12-04 with a test product (a copy of
Cable1/A without a target): held, set, calibrated, inspected PASS. Neither
change has been run on the production line yet.

### Added
- 開線校正 now also holds a product with no target brightness (LED, PCBA1 and
  any newly deployed product) when the camera is used. Such a product used to
  be inspected on whatever exposure its config or the global default held: on
  2026-12-03 a new product ran at 51170 us right after Cable1/A calibrated to
  22411 us, and its first frames scored as NG for being overexposed. The
  window now offers 設定目標亮度（需 PIN）, which opens the light calibration
  dialog to set a target on the golden sample, then continues as the ordinary
  line start. The engineering bypass works as before; saved images are never
  held. The first camera inspection of LED and PCBA1 after this release needs
  an engineer.
- The top bar's product selector chooses the model type too. A product/area
  with more than one model type gets one entry per type
  (`PCBA1 · B · YOLO`, `· Anomalib`, `· 混合`), YOLO first, so switching
  between YOLO and Anomalib no longer needs the engineering console. A
  single-type scope keeps its short name (`Cable1 · A`); the engineering
  console's model combo stays and is mirrored. The selector sizes itself to
  its longest entry (`app/gui/panels/top_bar.py`).

### Changed
- Both manuals are checked against 2.1.0 (`1190e0c`). Three statements had
  gone stale: OPERATOR_MANUAL §3.1 said the model type lives only in the
  engineering console and that a product with no target brightness shows no
  開線 chip, and ENGINEERING_MANUAL §5.6 said such a product is never held.
  Both now describe the top-bar model entries and the 設定目標亮度（需 PIN）
  path; the operator manual's line-start step and the engineering manual's
  new-product checklist (§6) say a new product needs a target before its first
  camera inspection. SECURITY.md records the new PIN-gated entry, which opens
  the existing light calibration dialog and adds no new write path.
- The RevisionNote records Yolo11_auto_train 0.6.0, which ships the pretrained
  resnet18 so PatchCore trains offline, and the Cable1/A sandbox results: the
  offline-trained PatchCore separates the labelled 2026-07-29 set (AUROC
  0.987; corrected 2026-12-28: split by image, so optimistic, see
  `[Unreleased]`) but flags 33 of 36 recent normal frames, so its validation row is
  marked BLOCKED until frames from several days after the 12-01 line-start
  calibration are available.

## [2.0.2] - 2026-12-03

PATCH on 2.0.1. An Anomalib model trained from a pretrained backbone now loads
on an offline station. This removes the station-side obstacle to the PatchCore
model that separated Cable1/A boards in the 2026-12-02 sandbox (corrected
2026-12-28: split by image, so optimistic, see `[Unreleased]`); no such model
is deployed yet.

### Fixed
- An Anomalib model trained from a pretrained backbone (PatchCore or Padim with
  `pre_trained: true`) could not load on an offline station. Rebuilding it
  fetched the backbone's pretrained weights from the network before the
  checkpoint replaced them, and failed with `LocalEntryNotFoundError`; the
  development machine hid this because it has the weights cached.
  `_load_model` now passes `pre_trained=False` to models that take it: the
  weights come from the checkpoint and the score is identical. Offline with
  empty caches, 2.0.1 failed 20/20 frames of a sandbox PatchCore and the fix
  scored 20/20 with a maximum score difference of 0.0. EfficientAd takes no
  such argument and is loaded as before.

## [2.0.1] - 2026-12-03

PATCH on 2.0.0. The station refuses an Anomalib model whose stamp does not
record the picture it feeds the model (spec GAP-19). The only package this
refuses is the PCBA1/B one in this repository, already marked unusable; 2.0.0
already required packages from Yolo11_auto_train 0.5.0, which records it.

In CI the executable's `--check-anomalib` stays import-only for PCBA1/B: the
CI checkout holds a Git LFS pointer, not the checkpoint (as it has since
2.0.0). A build from a checkout with the real file loads it and lists it as
refused by the station; that was verified in source mode before the merge.

### Changed
- ENGINEERING_MANUAL §15.2 lists the four model-file errors that GAP-02 turned
  into ERROR in 2.0.0, with the fix for each, and warns against switching a
  check off to keep the line running. Both manuals are checked against 2.0.0
  (`a3034f4`); the operator manual needed no change, as 系統異常 already covers
  a model error.
- The RevisionNote records the workspace integration CI for 2.0.0 (workspace
  PR #6, run 47025904641: 31 passed, 84.68% coverage), which the cut listed as
  not recorded.

### Fixed
- An Anomalib model trained on another picture than the station feeds it is
  refused (spec GAP-19). The station letterboxes each frame to `imgsz` with
  black bars and writes a JPEG before Anomalib sees it; a model trained on raw
  frames scores every station frame near 1.0. Yolo11_auto_train 0.5.0 records
  its training input in the stamp as `input_transform`, and the station now
  compares it with what `infer()` feeds (`core/anomalib_station_input.py`). A
  missing or different record is an ERROR naming the field and the fix, both
  on a model switch and at inference. The PCBA1/B package in this repository
  (trained on YOLO split images, no `input_transform`) is now refused; it was
  already marked unusable. `--check-anomalib` lists such a model without
  failing the build, as it still proves the bundle can load and score it; any
  other refusal still fails it. When Anomalib could not initialize, the ERROR
  now carries the reason instead of only "Anomalib 模型初始化失敗".

## [2.0.0] - 2026-12-03

Cuts everything accumulated since 1.2.0 (2026-09-22) into one MAJOR release.
Three things that ran under 1.2.0 are refused by 2.0.0, and each needs one
action before a station moves to it:

- **anomalib 1.x model packages** are refused: they carry no compatibility
  stamp. Retrain and package the model with Yolo11_auto_train 0.5.0, which
  writes the stamp the station checks. The PCBA1/B package in this repository
  is stamped but was trained on the YOLO split, so it scores every station
  frame near 1.0; it stays `baseline_only` and must not be enabled.
- **Python 3.10 environments** are rejected by the runtime gate. Use the
  `yolo_infer_py311` environment (Python 3.11) or the 2.0.0 executable.
- **Golden-sample baselines older than `golden-lab-registered-v5`** are
  refused as 舊版格式. Rebuild each product's baseline once.

Not validated on a running line: 開線校正, 模型補訓, 新模型, saved-image
verification and the GAP-02 ERROR path are verified by tests, image replay and
a sandbox, not on the production station. Whether the station already runs the
Python 3.11 executable is not recorded.

### Added
- Guardrail lint ratchet: CI now counts swallowed exceptions (`BLE001`, `S110`,
  `S112`, `E722`), oversized functions (`C901`, `PLR0912`, `PLR0915`) and
  hard-coded secrets (`S105`-`S107`) per file and fails when any count rises
  above `tools/lint_baseline.json` (468 findings on 2026-12-02). `# noqa` does
  not count as a fix. Run `python tools/lint_ratchet.py --update` after
  clearing old findings to lock the lower numbers in.
- `CLAUDE.md`: the project's scope (the in-use path and what is frozen), a
  definition of done that requires one real run (image replay through the real
  pipeline, a real window, or "not verified on the station") and a version
  record made with the change (a `[Unreleased]` entry here plus an
  `Unreleased` row in both RevisionNote workbooks, evidence filled in at the
  time, and a same-day version cut once a change to station behaviour is
  merged), and the exception-handling and test rules the ratchet cannot check.
- 新模型 page in the engineering console: train a model from scratch on images
  picked from disk, without opening the training project's own window. Pick an
  existing product (its ordered classes are read from the deployed ONNX model)
  or type a new one, add images, label them in LabelImg (opened through the
  training launcher's new `--label`), and submit once at least 20 images are
  labelled. The job is a `new_model` operator job kept under
  `new_models/<job_id>/`, apart from the accumulated retraining data, and shows
  up in 模型補訓 and the progress view like any other job. An existing product's
  new model is accepted and put live from 模型補訓; a new product is selectable
  after reloading models. The page reads job state through the shared job list,
  so a worker that died reads as failed (with 重新開始訓練, which resumes the
  checkpoint) rather than 訓練中 forever; keeps the worker's output in
  `worker.log` beside the job; estimates the remaining time from this run's
  epoch pace; and allows one new-model job at a time (`app/gui/new_model_page.py`,
  `core/services/new_model_job.py`, `core/services/model_class_names.py`).
- 開線校正: the light is no longer calibrated by itself at startup. On
  2026-11-30 the exposure loop ran at camera-ready on whichever board was in
  the fixture; a darker board set 25088 us and the normal board then failed on
  Green. The loop drives the whole frame's mean luma, so it now runs only from
  a 開線校正 window that opens once the camera is ready and the product is
  settled: the operator confirms the product (and can change it there),
  places its golden sample and presses 「已放好，開始校正」. Camera inspection
  waits until the calibration lands; a failure keeps the window up with the
  reason and returns to the configured exposure. A top-bar chip
  (`已校正 HH:MM`) shows the state and reopens the window. An engineer can
  bypass it with the PIN, which inspects on the configured exposure and keeps
  the chip amber. Changing product or camera session asks again. Products
  with no recorded target brightness are unaffected; saved-image inspection
  is never held (`app/gui/line_start_*`).
- The retraining progress view says whether a deployed retrain is actually
  live. A target with an active inspection release keeps inspecting with the
  model that release pins, so on Cable1/A a deploy that passed every gate
  used to show "部署完成" while the line kept running the previous model. The
  newest deployed job per target now reads 「已部署，尚未上線」 with both
  versions and where to activate a release. It reads 「部署完成，產線使用中」
  when the release pins the deployed weights. Weights are compared by
  SHA-256 (`core/services/deployment_liveness.py`). When the station state
  cannot be read, the view says it cannot confirm and never claims "live".
- `yolo11_inference.exe --check-anomalib` imports the bundled anomalib and
  verifies every packaged model. verify_build.py runs it as a required step.
- `annotate_info_panel` (global config, default `true`) and a matching
  "Show info panel" switch in the engineering panel's 顯示與輸出 group. Turning
  it off leaves the text summary off the saved annotated image while every
  box-level cue stays: each failing target still carries its own reason
  caption, so what failed and why remains on the picture; what goes is the
  run-wide summary that was covering a large part of a small frame.

  It is a display setting only -- the panel lines are still computed, no
  verdict or pipeline step changes, and NG evidence crops, the metadata
  snapshot and the Excel row are untouched. Because the panel is drawn at save
  time rather than composited at view time, results already on disk keep the
  panel they were saved with. The key is deliberately absent from the model
  config key allowlists: it is a station-wide display choice and must not ride
  along with a model release.

  The switch is held as a session override on `DetectionSystem` and re-applied
  wherever the config reaches the result sink, because `load_model_configs`
  rebuilds the active config from the pristine base config on every model
  switch and `reload_model_settings` re-reads that base config from YAML. A
  value written straight onto the active config would have survived only until
  the next switch, which is to say until the next inspection.

- A failure caption is now centered on the target it names and carries a
  pointer tail into that target's near edge. A caption is several times wider
  than the small box it describes, so left-aligning it left the caption
  stretching across its neighbours, and the eye assigns a label to whatever
  sits under its middle -- on a row of connectors it was genuinely unclear
  which box a caption belonged to. The tail settles the cases centering cannot:
  a caption pushed aside by a neighbour, or clamped by the frame edge, no
  longer sits over its own target at all.

- Box captions drop the reason code when a lone reason's detail already reads
  as the whole story: an out-of-order wire is captioned `#1 NG exp=Orange`
  rather than `#1 NG SEQUENCE exp=Orange`. The code returns as soon as a target
  fails more than one check, so a detail is never printed under a heading it
  does not belong to, and the panel summary and NG crop filenames name it
  either way.

### Changed
- Verifying with saved images no longer goes through the engineering console.
  With no camera in use the start button reads 選擇圖片並檢測: it opens the
  system file dialog (several images at once, last folder remembered for the
  session) and inspects the first; each further press, or Space, inspects
  the next (`檢測下一張（2 / 12）`). A strip above the button names the image
  and steps back or forward with ◀ / ▶; images or a folder dropped on the
  window are inspected the same way. The line-start chip is hidden then, as
  saved images need no calibration (`app/gui/image_queue.py`,
  `app/gui/panels/image_source_bar.py`).
- The inspection screen is laid out for the operator. A top bar carries one
  product selector (`Cable1 · A`), the release the line actually runs with a
  badge when it is not fully approved (`風險接受`, `有限試跑`), the camera /
  light / auto-trigger state, the clock, and the records and engineering
  entries. The right column reads top to bottom: a verdict lamp in the line's
  vocabulary (`OK` / `NG` / `系統異常`; records keep PASS / FAIL / ERROR), one
  row per check with a ✓ / ✕ glyph and where it failed (for example
  「位置 1、3 不符（應為 Red、Orange）」), the next action, the start button,
  the auto-trigger switch and the shift counters. Language and model type
  moved to Engineering → 一般與安全 → 一般設定. The screen fits a 1366x768
  panel: the column tightens on short screens and long verdict lists scroll.
- Colours and fonts come from the company CIS through one module
  (`app/gui/theme.py`): SINBON Blue for the primary action; CIS green, red and
  orange for OK, NG and warnings, each with a text colour that passes WCAG
  contrast (white on the CIS green is 2.3:1, so OK uses dark text); Calibri
  with Microsoft JhengHei. The theme is installed on the application, so
  dialogs opened without a parent no longer fall back to 新細明體.

- The ML stack moved together with the training project (2026-10): Python
  3.11, torch 2.13.0 / torchvision 0.28.0, lightning 2.6.6, anomalib 1.2.0 ->
  2.7.0, ultralytics 8.3.253, opencv-python and opencv-python-headless
  4.11.0.86. numpy stays 1.26.4 and onnxruntime 1.23.2. imgaug (an unfixable
  CVE, needed only by anomalib 1.x), open-clip-torch and jsonargparse leave the
  direct dependencies.

  YOLO verdicts do not move. On the new station env, the Cable1/A acceptance
  snapshot (250 images, full app pipeline) gives 0 verdict flips, 0 reason
  differences and 0 colour-detail differences against the old env, with p95
  latency 157 -> 133 ms. Recent production images of every active
  product/area give identical boxes and confidences.

- Anomalib inference was rewritten for 2.x and refuses models it cannot vouch
  for. A package must carry the training project's compatibility stamp, and
  the station rejects it if the stamp is missing (every anomalib 1.x model),
  the schema or class differs, the installed anomalib major.minor differs,
  the checkpoint is not the stamped file, or the stamped probe image no longer
  scores the same. YOLO keeps running either way.
  - Checkpoints load with `weights_only=True`.
  - Scoring applies the pre-processor's training-time transform. `model(x)`
    would use the export transform, which differs by up to 0.05 near the
    threshold. Scores equal `Engine.predict` exactly.
  - The NumPy-2 `np.sctypes` shim, the process-wide PosixPath patch and the
    Engine/PredictDataset path are gone.
  - PCBA1/B's EfficientAD was retrained under anomalib 2.7 (same recipe:
    1 epoch, 256 px, 280 normal images) and re-packaged with its stamp. It is
    still `baseline_only` and not deployment-grade.
- `OMP_WAIT_POLICY=PASSIVE` is set before torch loads (GUI.py, main.py). torch
  2.13's spin-waiting OpenMP threads put 10-25 ms spikes on YOLO
  post-processing next to ONNX Runtime.
- Launchers and docs use the `yolo_infer_py311` conda env. The runtime gate
  and the system check accept only Python 3.11 with the new pins, and CI's
  ubuntu leg moved to 3.11 on the lockfile.
- **The golden sample pre-shift check measures colour, not where the board was
  put down** (`golden-lab-registered-v5`; existing baselines must be rebuilt
  once). The v4 check sampled a fixed ~19x29 px window at image coordinates
  and took the worst of 16 cell medians. That window's top row was the crimp
  terminal and its side columns straddled the wire edge, so re-seating the
  board by a pixel flipped those cells between wire and board. Cable1/A failed
  almost every check this way: 10-05 read ΔE 35.6 on a board whose wire colour
  had not changed. The baseline was rebuilt 11 times and the limit was moved
  nine times (3.0 -> 100 -> 19.85) chasing that noise.

  Each frame is now aligned to an image stored with the baseline, using
  normalised cross-correlation, which a gain or offset cannot move, so the
  alignment cannot absorb a brightness drift. Each stable pixel is then
  compared with the same baseline pixel. A pixel is stable when no neighbour
  differs from it by more than ΔE 6. That rule is decided by the image's
  structure, never its colour, and drops edges, print and the terminal. Each
  cell judges the median of those paired differences. Replayed over all 30
  stored Cable1/A checks, every placement-only check falls to 1.3-8.2 (10-05:
  6.0). The three 2026-09-21 checks whose whole scene had changed still read
  25-74 and also fail the new alignment gate (score 0.36-0.45 against a floor
  of 0.7; placement scores 0.89-1.00).

  Limit proposals re-measure the stored images of earlier sessions against the
  new baseline instead of reusing their saved v4 numbers. The exact-exposure
  filter is gone: the calibration loop lands on a different exposure every
  day, so that filter left the history empty. Sessions that cannot be aligned
  and gross excursions are excluded instead. Cards show the aligned window,
  "對位 ±x, ±y px", and "—" for cells left out of the verdict. The table gains
  an alignment column. The exposure note reads "參考，不列入判定" rather than
  "相機條件已變動", which on an NG headline read as the cause. See
  `docs/operations/GOLDEN_SAMPLE_PREFLIGHT.md`.

- The annotated result image now marks failing targets as a distinct emphasis
  layer (`core/services/results/failure_marks.py`) instead of recolouring the
  same 2px outline a passing detection gets. A failing target carries a tinted
  interior, a light/dark/colour border sandwich, outward targeting corners, and
  a caption naming the reason -- colour swap, position shift, wrong component,
  missing item, or an unexpected extra -- with the reason codes matching the NG
  evidence crop filenames. The info panel gains an `NG xN:` line summarising
  the same targets for anyone reading the panel alone.

  The emphasis is drawn above the detection boxes and the info panel, so a
  defect is never buried by a neighbouring box, and captions of adjacent
  defects step out of each other's way rather than overlapping. Position
  expectation cues (expected box, expected centre, offset line) moved on top of
  the emphasis so the "where it should have been" hint stays readable.

- A failed sequence check now marks the box holding each out-of-order slot,
  captioned with the class that slot should have held (`#1 NG SEQUENCE
  exp=Red`). `SequenceCheckStep` records the expected and observed orders but
  not which box broke them, so `detection_sequence.sequence_mismatches` pairs
  the slots back to detections by re-deriving the same left-to-right ordering
  the decision used. It blames nobody unless the recorded `observed` can be
  reproduced from the detections exactly: a stale record would otherwise point
  an operator at an innocent part. A length mismatch stays unpaired for the
  same reason -- the extra or absent item is reported by its own check.

  The panel prints `Exp:` directly above `LR:` when the order fails, so what
  the board should hold and what it does hold read as two adjacent lines. `LR:`
  is no longer conditional on a colour check having run.

- Engineering's 資料與補訓 tab becomes 模型補訓: one page that walks the newest
  batch of the selected product through five steps (pick NG, label, train and
  gates, accept the candidate release, go live), each showing the batch's real
  state and, when stuck, why. After a deploy the line does not run yet, the
  page creates a DRAFT release that swaps only the YOLO model and keeps every
  other component of the active release
  (`core/services/retrain_release_candidate.py`), once per weight hash and
  only inside an engineering session. Step 3 lists the deploy gates from the
  deployment manifest (`core/services/deployment_gates.py`); a failed gate
  still shows only the training program's error text, because nothing else is
  persisted. Step 5 activates the candidate through the store's policy and
  compare-and-swap, refusing while inspection runs. The three places that
  proposed `inspection-v1.0.N` now share one numbering function.

- Every other window and dialog moved onto the CIS tokens: about 370 hard-coded
  colours (206 distinct values) across 27 files now read from
  `app/gui/theme.py`, so the engineering pages, review, retraining progress,
  history and golden-sample dialogs share the inspection screen's colours and
  Calibri/JhengHei type. The old green action buttons are SINBON Blue; green
  stays for OK, including the review triage's "pass" button. Colours that
  encode data keep their values: wire swatches, review-label hues, image-load
  status markers, training-route categories, the DUP purple, image backdrops
  and golden-sample overlays. `tests/test_gui_colour_tokens.py` fails on any
  new literal colour outside the theme unless it is listed there with its
  reason, and on Qt's full-saturation named colours (`Qt.red`, `Qt.green`...).
- The model-acceptance window joins the theme. Launched on its own
  (`start_model_acceptance.bat`) it now installs the CIS font and sheet, where
  every label used to fall back to 新細明體; its combination-test button is the
  primary action, the truth buttons carry the OK / NG colours, and its list
  and tables use the theme's OK / NG / warning text instead of `Qt.red` and
  `Qt.darkGreen`. Image panes in review, acceptance and the calibration
  preview share one dark backdrop token (`IMAGE_BACKDROP`); the review list's
  pure green / red row fills became the soft OK / NG tints.
- The inspection records page reads OK / NG like the inspection screen; both
  FAIL flavours read NG, and the yield line reads OK / (OK + NG). Records and
  the Excel export keep PASS / FAIL / ERROR.

- The retraining views judge a deployed job by the weights it recorded (the
  training side now writes them into `status.json`) instead of assuming the
  newest deployed job is the one on the station. A job whose weights were
  later replaced stops reading 「已部署，尚未上線」, and the 模型補訓 page
  says its deploy was superseded instead of building a candidate for it.
  Jobs from before the record keep the newest-job rule.
- 檢視 → 重新載入模型 logs what the next inspection will actually load: the
  active release's version, or config.yaml when there is none. It used to
  say "the deployed files" even where a release pins another config.

- The engineering console is laid out as pages, not a tab strip: a fixed
  side navigation (版本與上線, 模型補訓, 新模型, 設備與系統, and a new 一般與安全
  page for language, model type and PIN) replaces the tabs, whose bar
  shifted whenever a page grew a preview. The calibration live preview moved
  from above every page into the auto-trigger calibration it serves; action
  buttons no longer stretch across the page; the red full-width 鎖定工程師模式
  is hidden because the header's 返回檢測並鎖定 does the same. The version
  table shows a short source name with the full path as a tooltip, and the
  header title is bold again (the stylesheet's bold never reached the
  JhengHei fallback). Info chips and banners use the primary blue; green
  stays for OK.

### Removed
- `ModelVersionsDialog` (`app/gui/model_versions_dialog.py`) and its
  launcher. Nothing opened it since 模型與顏色版本 moved to the component
  inventory, and its version switch rewrote config.yaml directly, around the
  inspection-release path.

### Fixed
- A station whose color model or anomalib checkpoint file is missing now
  stops with an ERROR that names the file (spec GAP-02). Model-config
  validation used to switch the check off for the run and log a warning,
  unless `color_baseline_algorithm_enforcement` was strict. No station sets
  that, so every station failed open. Replaying saved Cable1/A boards with the
  color model renamed away turned two color-NG boards into PASS. A missing
  anomalib checkpoint did end in ERROR, but blamed a disabled "custom backend".
- The acceptance window's model-result pane showed white instead of the
  image backdrop whenever it held a message rather than a picture: with a
  `StyledPanel` frame Qt left the stylesheet background unpainted. The border
  now comes from the stylesheet.
- A refused Auto Mode start (no camera, no system, controller refused) or a
  camera loss during Auto Mode unchecked the box with signals blocked, which
  skipped the unlock of the product, area and model selectors. The operator
  could not change product until toggling Auto Mode on and off again.
- The window's minimum height followed the tallest page (inspection records,
  about 730 px) even on the inspection screen, so on a 1366x768 panel the
  status bar sat below the bottom of the screen.

## [1.2.0] - 2026-09-22

Cuts everything accumulated since 1.1.0 (2026-08-13) into one MINOR release.
New features and behaviour tightening, no break to any published contract: the
`incompatible` notes below concern colour-baseline artifact formats, which
`core/_version.py` states are versioned independently of the application.

Two items in this release have not been validated on a running line, and are
marked as such where they appear: the golden-sample illumination precondition
and Cable1/A's `stable_frames` reduction.

### Added
- `tools/system_check` -- a deployment preflight that answers whether a given
  Windows machine can run this application, and how fast it does, before
  anything else is installed on it. It ships as its own standalone executable
  so it can be copied to a bare station and double-clicked: no arguments, no
  Python, it finds the installation beside itself, runs every check,
  benchmarks the real ONNX model and holds the window open.

  Every threshold it applies is traceable to a file in this repository, and
  `--list-requirements` prints that table. Where the repository states nothing
  -- minimum RAM, minimum core count, any FPS or cycle-time figure -- it
  measures and reports without a verdict rather than inventing one, and the
  report names those gaps out loud. Two performance concepts are kept apart on
  purpose: the per-inference timeout `core/fusion_inference.py` enforces is a
  real constraint and is judged PASS/FAIL, while line cycle time is nowhere in
  the repository and so carries no verdict at all.

  Its two hard-won details are worth keeping: package versions of a *packaged*
  build are read from `_internal` metadata rather than by importing, because a
  frozen checker's own bundle is not the application's environment and
  trusting it reported eight false failures; and absence of a pure-Python
  package in a bundle is never evidence of absence, because PyInstaller keeps
  those inside the PYZ where nothing on disk reveals them.

- A pre-shift color check -- 燈光控制 > 顏色開線檢查 in the GUI, beside the
  illumination calibration it completes, and `tools/color_preflight.py` for
  engineers and for the cross-shift trend -- and the second half of an operator
  ritual that already existed. The station puts the golden sample
  in the fixture and runs the illumination calibration until mean luma is back
  inside tolerance -- which closes the loop on brightness, the cheapest axis to
  control, and leaves color measured against statistics from another day. The
  SOP said as much: brightness calibration does not correct a cast, and a
  suspected cast had to be chased through the light hardware. The first
  evidence of one was a misjudged board.

  The check reads one saved inspection of the reference board and reports, per
  color, whether it read as itself and how much threshold headroom is left
  against a reference recorded on a known-good day -- the same shape as
  `calibration.target_luma`. Headroom is judged as a *retention ratio*, not an
  absolute tolerance: margins differ by an order of magnitude between colors,
  so one absolute figure would let black collapse unreported while flagging
  ordinary variation in red. It reads a persisted result rather than driving
  the camera, so the same command answers the retrospective question -- point
  it at older snapshots, or `--trend`, and a cast that has been building for a
  fortnight is visible instead of remembered.

  It writes no baseline, by design. A statistic derived from one board at shift
  start has no evidence set, no holdout and no named approval, which is what
  the deployed-baseline contract exists to refuse; the remedies on failure are
  the illumination calibration or an escalation to a rebuild with sign-off.
  `--record-reference` writes only the reference margins, only under a name,
  and refuses a board whose colors misread or whose baseline is not the
  approved one -- recording either would make the fault the target for every
  later shift. Runs land in an append-only ledger under station data; a
  truncated line costs that run rather than the history. The reference is
  station-local and preserved by both deploy paths, so a version rollback
  cannot republish another day's numbers as the bar.

  The reference is bound to the SHA-256 of the baseline it was measured
  against, and is set aside as stale when that file changes. That binding is
  what makes the check usable *before* a station's baseline reaches the current
  contract: the first cut refused to record a reference at all in that state,
  which left every station unable to watch its own drift until an unrelated
  migration finished -- exactly the period when drift goes unseen. A baseline
  that cannot be shown to be current is therefore reported as WARN, not NG, and
  NG is reserved for a board that actually read wrongly. Reporting it as NG
  every shift until the migration completes would only teach operators that NG
  means nothing; the enforcement that should stop a line for it is
  `color_baseline_algorithm_enforcement: strict`, which refuses the load.

  The dialog and the command share one evaluation service rather than each
  resolving the station's board, its reference and its baseline provenance for
  itself -- including which remedy to name, so neither can end up telling an
  operator to check the lighting when the lighting is fine and the reference is
  stale.

  The panel shows the evidence rather than describing it. Per colour it carries
  the crop the station saved, veiled outside the largest connected region
  matching the colour's envelope -- the veil is the difference between seeing
  the wire and seeing what was judged, and its shape is not a rectangle, since
  v6 measures the whole detection box rather than a fixed geometric sub-crop
  -- beside a plot of today's pixels inside the envelope the baseline recorded:
  its min/max box, its 10th-to-90th percentile core, and its mean as a cross.
  A margin is one number standing in for a distribution; it says how much room
  is left but not in which direction, and a colour drifting toward its
  neighbour looks nothing like one losing saturation.

  Three things that decide whether that picture tells the truth:
  - The plot frames the envelope rather than the channel. Red lives within a
    few degrees of hue out of 180, so a full-scale axis draws its envelope as a
    speck; the window covers the envelope and the bulk of the cloud, so a drift
    outside the envelope stays visible instead of being clipped into the border.
  - The axis pair is chosen per colour. Black's recorded hue spans the circle,
    so plotting hue for it would draw a box around the whole chart and imply a
    tolerance that does not exist; saturation and value are what its envelope
    pins down.
  - The cloud is drawn as density, not as a scatter of equal dots. The measured
    region is a wire against a board, and after the runtime's own saturation
    pass the background is still in frame -- an equal-weight dot makes two
    hundred background pixels look exactly as important as two hundred wire
    pixels, while the colour check judges the dominant colour. On a scatter the
    mean of all measured pixels reads as a drift the dominant cluster does not
    have.

  The pixels in the box that are *not* this colour are veiled, and the share
  that is counts as `命中`. That answers a question the numbers
  had been hiding: the wires run diagonally through an axis-aligned box, so
  part of every measured region is board -- and the baseline's own
  `coverage_mean` (0.17 to 0.41 on Cable1/A) says the same thing in a figure
  nobody reads.

  The share is taken over the denominator the runtime itself divides by, which
  differs per colour: the saturation-gated pixels for a chromatic colour, the
  whole region for black, which is scored on the whole crop against its learned
  coverage. One share for both would describe a calculation the line does not
  perform for four colours out of five -- against the runtime's denominators
  Cable1/A reads 67% to 73% for the chromatic colours and 57% for black, where
  a single whole-region figure would have said 45% to 66%. It is deliberately
  not compared against `coverage_mean`, which was measured with the
  calibration's dominant-hue mask rather than a plain envelope test; its value
  is its own trend, computed the same way every shift, where a fall means the
  box is catching less of the wire than it used to.

  Crops are paired to colour measurements by the detection index in the crop's
  filename, not by list position. The station writes a crop only for a usable
  bounding box, so position pairing puts one wire's picture beside another
  wire's numbers from the first skipped detection onward, and a crop naming a
  different class is dropped rather than shown.

  The verdict leads as a phrase rather than a code ("可以開線" / "不要用這片放行"),
  states read as words with the identifier the ledger records kept in a
  tooltip, and the notice and remedy show their lead sentence with the full
  wording on hover. It reuses the application's own palette and action-button
  styling rather than introducing a second visual language. Both report how old the inspection they read is, because reading a
  saved result has exactly one trap: an operator who forgot to trigger one
  would otherwise be judging this shift on last week's board. The dialog is
  non-modal and watches for the next inspection, so the golden sample can stay
  in the fixture while the operator presses 開始檢測 and the table updates.
- One place decides whether a stored color baseline may be trusted:
  `core/color_baseline_contract.py` owns the current algorithm version and the
  single reader of the algorithm an artifact records for itself. A baseline is
  not a free-standing table of numbers -- `coverage_mean` and the sampled
  envelopes only mean anything against the crop geometry they were measured on
  -- and pairing statistics from one geometry with a runtime that measures
  another does not fail loudly, it shifts every score. Three parties now consult
  the same function instead of each comparing its own imported constant.
- The station setting `color_baseline_algorithm_enforcement` decides what the
  runtime does with a baseline whose algorithm cannot be shown to be current:
  `warn` (the default) records it and carries on, `strict` refuses to load it.
  The default is permissive on purpose -- a code update alone must not be able
  to stop a line that needs a rebuilt baseline first -- so it is meant to be set
  to `strict` once such a baseline is deployed. An unrecognized value resolves
  to `strict`, because the key is absent unless somebody set it and honouring a
  typo as `warn` would grant the opposite of what the config asked for.

### Fixed
- Auto-trigger latency is counted in camera frames, and one frame was being
  spent on nothing. `PRODUCT_APPEAR` existed only to advance the state
  machine: presence had already been confirmed by `appear_frames`, and
  stability was not scored until the frame after. It now judges the frame on
  which it enters `WAIT_STABLE`. The same number of stable frames is still
  required and every per-frame quality bar is unchanged -- a blurred frame
  still cannot trigger, a removed product still resets -- so this buys a whole
  frame (~67 ms on the Cable1/A station) without relaxing anything.

- The golden-sample check could run while the light was still moving, and then
  blamed the board. Illumination auto-calibration runs at camera-ready; when
  it cannot converge it logs, flashes the status bar and marks the scope so it
  will not retry, and *nothing outranked that*. All four preconditions could
  read green while the station sat outside its own luma band, three
  inspections would run at the wrong brightness, and the result came back as a
  colour deviation at some position -- sending the operator to inspect the
  board and the colour model, both of which were fine. Measured on the station
  at the time of writing: luma 90.6 against a target of 56.0 ± 2.0.

  The loop's outcome is now recorded (converged, not converged, crashed, or no
  target configured) and a fifth precondition, 照明已收斂, reads it. It reads
  state rather than measuring, because the readiness panel polls twice a
  second on the GUI thread where grabbing a frame would both stall the
  interface and contend with the camera. It never blocks on something it does
  not know: a station that has never calibrated, or has no recorded target,
  passes -- refusing a daily check over a missing reading would stop a line to
  protect it from a measurement nobody asked for.

  Not yet exercised against a real line start; the failure it prevents was
  reproduced from recorded state, not from a live run.

- Stats Color's baseline contract is now `stats-robust-v6`. Every color,
  black included, is measured over the whole detection box restricted to its
  largest connected match, instead of a fixed geometric sub-crop
  (`color_roi_policy`'s inset plus a further center-crop). A wire's position
  and curve vary board to board; a fixed crop assumed a fixed position, which
  discarded real wire pixels on boards where it did not sit where the crop
  expected and admitted board background on others. Verified on a real,
  previously misjudged board (a red wire the fixed crop had sampled down to
  2.6% coverage, scored Green and failed the board): the new measurement no
  longer collapses on it, and a 252-photo, 1518-detection sweep of the
  station's own acceptance set agrees with the detector's own class 95.0% of
  the time with the geometry contamination this replaces gone from the
  disagreements.

  Black drops `coverage_mean` entirely rather than replacing it: that figure
  recorded how much of a *fixed, differently framed* crop matched during
  calibration, a property of that crop's geometry rather than of black, and
  was already the first fragility stats-robust-v5 paid to fix once. A region
  already isolated by connectivity does not need a second, geometry-coupled
  number to normalize away contamination it no longer contains; black's score
  is now its matched region's own share of the whole box. This changes the
  scale of every black score -- a v5-era threshold does not carry over and
  needs remeasuring against real data during each station's v6 rebuild, not
  guessed at here.

  `color_checker.py` no longer applies `color_roi_policy`'s inset to the crop
  it scores (only the policy's `min_size` degenerate-box floor still applies),
  and the baseline rebuild pipeline's evidence collection and per-crop
  sampling were the same fixed-crop shape and are updated to match --
  otherwise a freshly rebuilt v6 baseline would be measured against a
  different geometry than the runtime scores it with, the same class of
  mismatch this replaces. `color_roi_policy` is still read and recorded for
  stations and artifacts that have not migrated, and the pre-shift candidate-
  geometry comparison above still answers a real question about where a wire
  sits in its box -- but neither influences the v6 score.

  `Yolo11_auto_train`'s parallel color gate is updated the same way, verified
  against the shared conformance fixture (rule: after touching color logic,
  `generate_color_conformance.py --check` in the workspace repository must
  stay green) -- 19 of 21 cases agree outright, and the one recorded
  divergence (`desaturated red`, already documented as the training gate's
  intentionally stricter default) still diverges for the same recorded
  reason, not a new one.

- A disabled position configuration is no longer used as spatial evidence for a
  missing item. `build_missing_item_locations()` read `expected_boxes` without
  consulting `enabled`, so a station that had deliberately turned position
  checking off still got missing parts annotated at coordinates nobody was
  maintaining -- boxes drawn with the authority of a check that was not running.
  `ResultHandler` applies the same gate at its own lookup.
- Repeated expected positions no longer collapse onto one another. `used_keys`
  started empty, so an expected box already claimed by a real detection could be
  handed to a missing item as well; it is now seeded from the detections' own
  `position_expected_key`.
- The annotation panel names every missing item, not only those a location could
  be resolved for. The `Missing:` line was built from `missing_locations`, so an
  item with no usable expected box -- the ordinary case once the gate above
  applies -- vanished from the operator's summary instead of being named without
  a box. `missing_locations=None` still means "the caller resolved nothing, fall
  back to expected boxes", while an empty list is now an explicit "draw no
  locations".
- Operator version activation and rollback no longer drop the station's color
  contract fields. `STATION_LOCAL_FIELDS` in
  `core/services/model_version_registry.py` carried no color field at all while
  activation overwrites the live `config.yaml`, and no version snapshot on disk
  carried `color_roi_policy` -- so switching or rolling back a model version
  silently republished the default geometry over a station running an inset.
  Under v5 the deployed baseline then describes a geometry the station no longer
  measures in: `strict` raises and the line stops, `warn` keeps scoring through
  the wrong crop. For these three fields the live station wins including its
  absence, so a snapshot cannot supply a foreign value either.
- Baseline rebuilds cover the colors the station actually inspects, taken from
  its `expected_items`, instead of a hardcoded five. A station with a different
  palette rebuilt the wrong set: colors it does inspect kept their old
  statistics, and the report named colors it does not have. Repeated positions
  collapse to one color and generic detector classes are excluded, which is the
  same line the runtime draws when it narrows the palette.
- Adding a color the deployed baseline cannot score is caught at startup and
  names the color. The runtime folds an unscoreable candidate into every item's
  verdict, so one unknown or misspelled name in `expected_items` made every
  board fail the color check indefinitely -- under `warn` as much as `strict` --
  and nothing compared the configured colors against the baseline's vocabulary.
  A rebuild still refuses to introduce a color the base baseline lacks, and now
  says why: there is no predecessor to measure drift or regression against, and
  nothing to fall back to when evidence runs short.
- `StatsColorBaselineRebuilder.build()` refuses to write a baseline with no
  `color_roi_policy` stamp. The runtime always resolves a geometry and always
  compares it to the recorded one, so an unstamped artifact loads at no station;
  it was being discovered after the sign-off, when the evidence was gone.
- The acceptance picker and the publication gate now ask what the line asks.
  Both checked only the algorithm label, which says which rules measured the
  statistics and nothing about the geometry or tuning they were measured under,
  so a baseline could be offered, selected, accepted over a full sample set, and
  then refused by the runtime. Both now pass the live station's
  `color_roi_policy` and complete `color_decision_tuning`, resolved through one
  shared `core/services/station_color_settings.py`; the candidate door also
  reads the artifact's own provenance rather than trusting the store's label,
  because a candidate whose statistics were never rewritten has been seen
  carrying a current label. The component catalog stops showing such a candidate
  as VERIFIED.
- `_supported_candidates` no longer collapses "a palette was configured and the
  model can score none of it" into "no restriction". That widened a wrong
  palette into the full vocabulary and reported a measurement taken against
  colors nobody asked for; it now returns an empty palette, which the checker
  fails closed on. `None` stays reserved for a station that configured no color
  palette at all, generic detector classes included, so a station naming only
  those is unaffected.
- `tools/color_verifier.py` stopped applying two rules the runtime no longer
  has. Its envelope report short-circuited on the black and yellow indicators,
  returning that color's raw coverage as a confidence with every other color
  zeroed -- so `envelope_ratios`, documented as a per-color report, carried one
  number and four zeros. Both indicators are now reported without adjusting any
  score. Its sampling margin was 0.12 while the runtime measured at 0.15, which
  made the report and the verdict describe different regions of the same part;
  it now takes the runtime's constant. `ORANGE_RED_TIE_MARGIN` and
  `GREEN_DOMINANCE_RATIO`, left behind unreferenced when the verdict moved to
  the runtime, are gone.
- Stats Color's baseline contract is now `stats-robust-v5`. Calibration and
  runtime share one per-axis center-crop helper, so an elongated 300x100 ROI is
  measured as 210x70 on both sides instead of 210x70 during rebuild and 270x70
  at runtime. Every v4 artifact is intentionally incompatible with v5.
- Baseline rebuild and holdout validation now use the live station's complete
  resolved `color_decision_tuning`, and artifacts record that full effective
  mapping plus the tuning behind any preserved base colors. Strict runtime
  loading rejects missing or different tuning, including a same-path config
  change that would otherwise reuse the cached checker.
- The Yellow shortcut no longer returns before the other colors are scored.
  Its Yellow/Orange ratios remain in diagnostics with no score adjustment so
  Cable1/A regression can measure the shortcut's removal before a replacement
  tie-break is calibrated.
- `StatsColorChecker` now distinguishes no restriction (`allowed_colors=None`)
  from an explicit empty or wholly unsupported vocabulary, which fails closed.
  The unused Black decision knobs and their misleading example configuration
  were removed; v5 Black remains driven solely by learned S/V, LAB and coverage.
- Color verification without an explicit product palette now scores the full
  model vocabulary instead of using YOLO's class as its only candidate, which
  made the verifier circular and could hide a Red/Orange disagreement. Every
  explicitly configured color must now exist in the loaded model; a partial
  intersection no longer silently drops misspelled or absent colors.
- Strict baseline compatibility now binds the artifact to its complete
  `color_roi_policy`, not only to the algorithm label. Rebuild artifacts
  record their geometry and the base geometry behind preserved colors; runtime
  policy changes re-run compatibility even when the model path is unchanged.
- Strict color-baseline enforcement now treats a missing configured color model
  as a configuration error. It no longer silently disables color inspection,
  which lets detector-only bundles fail closed until the station's approved v5
  baseline is present.
- Color baseline rebuilds took their sampling geometry from the model version
  config snapshot, which cannot carry it. `color_roi_policy` is a station-local
  field that a model deployment preserves rather than replaces, so no snapshot
  had ever recorded one, and every rebuild resolved it to the default of no
  inset -- sampling the full detector bbox, the exact geometry the policy exists
  to move away from. It failed silently, because every resulting statistic is
  well-formed and only measured somewhere else. With the correct geometry the
  same 215 samples rebuild all five colors; with the snapshot's default all five
  were rejected by the drift guard and reverted. The guard was right and has not
  been loosened: the input was wrong. The geometry now comes from the live
  station config, a missing one refuses the rebuild rather than defaulting, and
  the report records which file it came from.
- A candidate could claim the current algorithm for statistics it had not
  produced. A rebuild that preserves a color copies that color's numbers from
  the base, so the file honestly records the current algorithm while part of its
  statistics were measured by whatever built the base. One rebuild whose five
  colors were all preserved came out byte-identical to the deployed baseline,
  stamped as current, and passed every gate -- the gate vouching for the thing
  it exists to catch. Candidates now record `preserved_colors` and
  `base_algorithm`, and a mixture is compatible only when the base was current
  too, which still admits the ordinary case of preserving a color that ran short
  of evidence.
- The compatibility gate covered one of the three doors into "compare or publish
  a color baseline". Baseline candidates were checked; color profile packages and
  release publication were not. A package built from an excluded candidate stayed
  selectable while its own source was withheld -- packaging copies the statistics
  but not the geometry behind them -- and because such a package still carries
  every required statistic, it would not have failed closed: it would have
  produced a healthy-looking, wrong comparison. Publication was worse, being the
  only door that reaches the line: the builder authenticated schema and sha256
  and never looked at the algorithm, so any acceptance report written before the
  current algorithm could still publish the baseline it had compared. Both are
  now gated, publication preferring what the report recorded over the artifact as
  it stands today, since an artifact can be rebuilt in place after acceptance ran.
- Acceptance reports record the algorithm behind each stored color model, so a
  report stays judgeable once the rebuild algorithm moves on. Reports written
  before this field simply have no entry, which reads as "cannot be established"
  rather than as compatible.
- The rebuild dialog shows why a color needs a human look. Hue spread, chroma
  collapse, a low dominant fraction and a holdout floor miss were recorded as
  machine codes in the report file only, so `REVIEW_REQUIRED` asked the operator
  for a judgement while withholding what the judgement was about. The measured
  values go to the tooltip so a row stays scannable.
- Cross-implementation conformance tests between the runtime color checker and
  the training-pipeline color gate. The two are separate code bases judging the
  same product, so a decision rule that moves on one side and not the other lets
  a model clear the gate and behave differently on the line, and neither
  repository can notice on its own. Both carry a byte-identical
  `tests/fixtures/color_conformance.json` with the color model embedded, so
  each suite is self-contained; the workspace CI asserts the two copies still
  match. Legitimate differences are recorded under `known_divergences` with the
  reason rather than smoothed away.
- `tools/duplicate_filter_ab_report.py` produces the report_only versus suppress
  A/B report that section 10 of the cross-class duplicate proposal lists as a
  blocking gate, and counts pilot progress toward the section 15 threshold.
  Nothing produced that report before: the duplicate audit reports which boxes a
  policy would suppress, while the named approvers sign for what happens to the
  board. The replay drives the production filter, count, sequence and finalize
  steps rather than reimplementing them, and anchors its fidelity check on the
  mode each snapshot was recorded under, so a snapshot today's code cannot
  reproduce is excluded from the ledger instead of being presented as evidence
  about today's code. Gate progress counts only runs the line actually made in
  report_only; suppress-recorded snapshots stay valid A/B material but cannot
  pad a report-only denominator. The report states what it cannot prove: the
  code revision is an operator declaration (snapshots record config hash and
  model version but not the revision that produced them), and full-shift
  coverage is left to a named attestation instead of a computed guess, which
  keeps the gate unsatisfied until someone signs for it. Its first run over
  `Result/20260819` reports zero report-only inspections, so the section 15
  count stands at 0/500.
- Acceptance color discovery now reports the in-scope artifacts it withholds
  instead of dropping them silently. `discover_color_variants()` returns a
  `ColorVariantDiscovery` carrying both the selectable variants and a
  `ColorVariantExclusion` for each in-scope baseline built by a superseded
  algorithm, and the matrix dialog lists those as unselectable rows stating
  why. Out-of-scope artifacts are deliberately not reported, and a revoked
  revision stays unlisted because the operator already knows it was revoked.
- The matrix dialog states whether the selected scope has any stored color
  model at all, so a station that never had a color baseline is no longer
  indistinguishable from a broken tool.
- The acceptance window's main page now has a 顏色模型 selector, so a single
  inference run can be pinned to one stored color model instead of always using
  whatever the station has active. The default entry keeps the previous
  behavior, unusable entries are listed but cannot be selected, and the chosen
  model travels with its version-matched model config because the override
  cannot be staged without one. Nothing here activates or edits a color
  version.
- Color ROIs are now cropped by a shared, config-driven `ColorRoiPolicy`
  instead of by each caller's own margins. Cable1/A insets 20% from each side
  horizontally, nothing vertically, with an 8 px floor, because the wires run
  horizontally and a box drawn around one routinely catches its neighbour --
  measured at 30-50% of each crop's chromatic content. Inference, the rebuild
  dialog and headless recalibration all read the same policy, so the geometry a
  baseline was calibrated on is the geometry the line measures with, and
  deployment preserves an approved `color_roi_policy` rather than letting a
  training output overwrite the station's sampling geometry silently.
- Black is decided from its learned S/V and LAB envelope, normalized by the
  baseline's `coverage_mean`, in both the runtime and the training gate. The
  hand-written `s < 50 & v < 80` shortcut is gone. It was neither learned nor a
  clean rule: its statistical baseline scored 3.6% on its own holdout while the
  hand-set threshold had about 1% of headroom on real crops, which is what made
  an earlier consistency cleanup able to reject every good board. A missing or
  malformed `coverage_mean` now fails closed instead of scoring against a
  reference that does not exist.
- The rebuilder moves to `stats-robust-v4` and gains an absolute per-color
  holdout floor of 0.90 alongside the existing relative check. The relative
  rule alone kept a baseline that was no better than a bad predecessor: Black
  sat at 3.6% indefinitely because each new proposal was merely "not an
  improvement". Black's hue drift is now reported as `null` rather than 0.0,
  since hue is undefined for it and a zero read as "no drift".

  Measured on the 250 confirmed Cable1/A acceptance samples: false rejects fall
  from 16 to 4 on the deployed baseline -- the gain is the ROI policy and Black
  v4, not the baseline itself -- and to 3 with a v4 rebuild. Escapes stay at
  0/77 throughout. A v4 candidate reaches READY with all five colors REBUILT
  and 100% holdout, no safety preserve and no review-required color.
- Reverted two changes to the black shortcut that looked like cleanups and
  were not. Reporting the fired rule's margin instead of coverage, and sharing
  the center crop with the other paths, each moved black's score by more than
  the ~1% of headroom its threshold has on real crops: a genuine black region
  went from 0.50 to 0.02, and every good board on the Cable1 acceptance set
  was rejected. Coverage is what the threshold was calibrated against and is
  restored; the incoherence of scoring a mean-rule decision with coverage is
  now answered by naming the rules that fired in `debug.black_rules`, which
  costs nothing, rather than by moving the number the verdict depends on.
  Unifying the three center crops remains worth doing, but it is a
  recalibration and has to move the threshold in the same change.
- `tools/color_verifier.py` now reports the verdict the line actually reaches.
  It calls `StatsColorChecker` -- the same object the inspection pipeline uses
  -- instead of carrying its own scoring. The two had drifted into different
  policies and agreed on only 8 of the 15 shared conformance cases: a plain
  bright red came back `Unknown`, and a red region catching an orange edge came
  back `Orange` with high confidence. The envelope check it used to decide with
  survives as its own reported signal, `envelope_ratios` and `envelope_match`,
  so "does this sit inside the baseline's recorded range?" is answered beside
  the runtime's verdict rather than in place of it. The parallel decision chain
  -- `_initial_prediction`, `_apply_color_rules` and the Orange/Red and Green
  rules -- is deleted rather than left unreachable, since an idle second
  opinion is how the two drifted apart. `--edge-margin`, `--sat-threshold` and
  `--min-valid-pixels` now shape only the envelope report;
  `--ratio-threshold` still shapes the verdict, as the runtime's default
  threshold.
- A color's baseline is now sampled from the crop's dominant hue rather than
  from every saturated pixel in it. A detection box drawn around one wire
  routinely catches part of the next, and the sampler fed those neighbours
  straight into the named color's statistics: in the stored evidence this is
  the norm, not an edge case, with Red spanning 2..78 and Green 16..94 in the
  same file and Red's mean landing on 20.7 -- amber. The dominant hue is
  located on a circular histogram so a color sitting on the 0/179 seam is
  found as one cluster instead of being split and half discarded. Crops of a
  single color are unaffected. How much of each crop's chromatic content was
  kept is recorded as `dominant_fraction_mean`, and a color whose evidence was
  mostly *not* the color it names sets the candidate to REVIEW_REQUIRED --
  the baseline is clean either way, but boxes containing more neighbour than
  subject are a detection problem the reviewer should hear about. The value
  reported is the rejected proposal's, not the preserved baseline's, since
  that is the evidence being judged. `ALGORITHM_VERSION` moves to
  `stats-robust-v3`: baselines built before and after are not comparable.
- `tools/color_verifier.py` now states, at the top of the file, that it does
  not answer "what does the line decide?". It applies a stricter
  envelope-based policy than the runtime -- every color matched against the
  recorded `hsv_min`/`hsv_max` box, with anything under `MIN_HSV_MATCH_RATIO`
  zeroed -- while the runtime uses hand-tuned open-ended gates for red, orange
  and green. Measured on the shared conformance cases the two agree on 8 of
  15: the tool reports `Unknown` for a plain bright red whose V sits just past
  the baseline's recorded 99th percentile, and reports `Orange` with high
  confidence for a red region catching an orange edge. Neither policy is wrong
  in itself, but the name invited the other reading and nothing recorded the
  difference. `tests/test_color_verifier_divergence.py` pins it so it stays a
  documented choice rather than something found the hard way during a
  confusing tool run.
- A rebuilt color baseline whose evidence does not look like a single color
  now asks for human review instead of arriving marked READY. The existing
  safety check measures *drift* -- how far the new center moved from the
  approved one -- and misses pollution that leaves the center in place: in the
  stored evidence one Green proposal drifted 13.7, inside the 18.0 limit,
  while its hue ran from 5 to 173. Two complementary measurements are now
  recorded per color and reported in `report.json`: `hue_spread`, the circular
  width of the hue evidence, and `chroma_retention`, the saturation kept
  relative to the approved baseline. Either one out of range sets the
  candidate to REVIEW_REQUIRED, which the rebuild dialog already renders as
  「需人工檢查」. Neither ever rejects a rebuild on its own: the thresholds are
  calibrated on ten stored baselines, and wrongly blocking a good rebuild is a
  production problem too. Applied retrospectively they flag all eight
  problematic stored candidates and leave the one approved baseline untouched.
- A color baseline is no longer built out of background pixels. When fewer
  than `sample_size` pixels in a crop matched the kind of pixel the color is
  made of, `_sample_color_pixels()` discarded its mask and sampled *every*
  pixel instead -- so a crop that is mostly unsaturated background produced a
  "color baseline" made of that background, while the coverage recorded
  alongside it reported 0.00. Such a crop is now dropped, the dropped ids are
  recorded in the summary as `skipped_crops`, `count` reports the crops the
  statistics were actually built from rather than the crops offered, and a
  color with no usable crop at all fails the rebuild instead of producing a
  signable baseline. The pixel floor itself is unchanged and now named, since
  raising it would reject crops the line currently accepts.
- Color check no longer passes a region it never measured. When no pixel
  cleared the saturation gate, `StatsColorChecker` answered with a hard-coded
  `black: 0.7` -- a score picked to clear black's own threshold, invented for a
  ROI carrying no color evidence, and written past the caller's allowed color
  vocabulary. A washed-out or unlit region therefore passed the color check,
  and because the result also read as a trustworthy measurement it overwrote
  the detector's class, carrying the wrong label into the review dataset that
  retrains the detector. The absence is now reported and fails closed,
  including when a product configures a threshold of zero.
- Hue is now averaged on its circle at both ends of the baseline contract.
  OpenCV hue wraps at 0/179, but the mean was taken linearly when the baseline
  was written and again when a region was scored, so red samples at 3 and 178
  averaged to ~90 -- green. A dim red part crossing the seam was classified
  Green outright, and even a bright one lost a quarter of its score to a color
  it does not resemble. Existing `color_stats.json` files keep working; a
  baseline whose samples straddle the seam needs recalibration to benefit.
- A detection whose box is degenerate or lands outside the image no longer
  takes down the frame. Cropping it blind produced an empty array, which
  OpenCV answers with an assertion failure that escaped the whole pipeline: one
  unusable box became a frame-wide ERROR, and in the async pipeline it tripped
  the stop event and halted the line. The item now fails closed on its own and
  the result reports `unmeasurable_roi` rather than claiming every ROI was
  evaluated. Bbox cropping is shared with the crop-saving path, which had the
  same gap.
- Fusion runs measured color from the wrong image. `processed_image` is the
  clean image detections were measured on, and both the color checker and the
  result sink depend on that; the fusion merge pointed it at `result_frame` --
  the YOLO overlay drawn onto the anomalib heatmap -- so color was read from
  heatmap pseudo-color plus the drawn box borders, and the saved annotation was
  drawn over an already-annotated frame. The overlay remains available as
  `result_frame` and the heatmap as `heatmap_path`.
- An activated `global` color revision now reaches the `color_qc` checker.
  `ColorCheckerService` dropped `default_threshold` on that path and
  `ColorQCEnhanced` had no way to accept it, so the revision was silently inert
  for every product on that checker while the run log still announced it as
  applied. It now applies, returns to the model baseline when a later product
  restates nothing, and rejects a malformed value without leaving partial
  state.
- A color whose baseline lacks `hsv_mean` or `lab_mean` no longer outscores one
  that has them. The absent similarity term defaulted to a perfect 1.0 and
  still collected its full 0.2-0.3 weight; absent terms are now dropped and the
  remaining weights renormalized, which is a no-op when every statistic is
  present.
- The hue membership test used for colors without a dedicated rule now survives
  the 0/179 seam, so a margin pushing a range past either end -- or a color
  calibrated around hue 0 -- no longer reads as "never matches".
- Malformed color statistics are rejected at load with the offending key named,
  instead of loading and failing later as an IndexError inside the matcher.
- The black shortcut no longer reports a confidence unrelated to the rule that
  fired, which could produce "this region is black, and black is NG" in one
  result.
- `_compute_hsv3d_hist` no longer swallows an OpenCV failure in silence. The
  pure-Python path exists for environments without cv2, not as a shock absorber
  for runtime errors: it is ~11x slower per ROI and blows the inspection
  latency budget. Anything falling back is now logged, and an empty region is
  rejected before it reaches OpenCV.
- Release activation, rollback history, and retention cleanup now use
  recoverable commit points so database, audit, and filesystem failures cannot
  leave an active blocked release or silently orphan inspection evidence.
- Pilot, preflight, and duplicate-audit evidence now fails closed on wrong
  scope, incomplete inputs, stale configuration, unsafe output paths, and
  runtime policy mismatches.
- Pytest now isolates workspace discovery from live station data and rejects
  environment changes that redirect tests into production paths.
- The acceptance window kept one full-resolution annotated preview per inferred
  sample and never released any of them, so running a batch of a few hundred
  station images accumulated several GB of QPixmap and the process died with no
  traceback. Previews are now stored at display size and capped, evicting the
  least recently viewed. A record whose preview was released says so instead of
  reporting itself as never inferred.
- An acceptance run using a selected color model recorded the deployed color
  model's hash instead of the one it actually used, because the run supplied no
  model identity and the service fell back to the identity on disk. The
  override itself was applied all along; only the recorded evidence disagreed,
  which made a working override look ignored.
- The matrix result table and the version workspace's validation table printed
  a whole-verdict count (誤殺／漏檢) next to a color-only rate (顏色誤殺率／
  顏色逃逸率), so no denominator a reader could guess turned the one into the
  other and identical, reproducible runs read as non-deterministic. Every
  metric now renders as `張數（比率）` in a single cell, the headers name which
  family they belong to and carry the exact denominator as a tooltip, and a
  count whose denominator is empty reports UNKNOWN with the reason instead of
  a zero that reads as a clean sheet.
- The matrix table showed `0` in 相較首組變動 both for the reference row itself
  and for a row that matched the reference. The reference row now says 基準組.
- Committing an acceptance run discarded every result outside that run, so
  推論目前圖片 and 推論未完成圖片 silently wiped the machine verdicts of every
  other sample while reporting a successful atomic commit. The two partial
  buttons could therefore never converge on a complete manifest: each one
  re-created the pending set it had just cleared, leaving 全部重新推論 as the
  only route to a snapshot. A committed batch now clears only results whose
  `artifact_bundle_sha256` differs from the incoming one, because the property a
  formal snapshot needs is that every result came from one identical artifact
  combination — not from one invocation. A formal snapshot accordingly accepts
  several completed runs of one bundle, and still rejects a mixed bundle, an
  untracked result, or a run that never reached COMPLETED. Starting a partial
  run that would discard another combination's results now asks first, so the
  operator decides instead of discovering it from a table that emptied itself.
- `calculate_acceptance_metrics()` raised on a confirmed sample carrying no
  OK/NG verdict, and the acceptance window called it unguarded on every render.
  One hand-edited or restored-from-old-backup row therefore threw out of a Qt
  slot each time the scope was opened, taking the summary bar and snapshot
  comparison with it. Such rows are now counted as `malformed`, excluded from
  `confirmed` and from every rate so no denominator is inflated, and shown in
  the summary bar as 真值異常. Rejection stays at the two decision points that
  can act on it: the acceptance gate and a formal snapshot.
- The fusion→yolo color-scope rule existed as five separate copies across the
  acceptance window, its inference worker, the gate, the matrix, and the matrix
  dialog, and they had drifted: the window's copy did not lowercase the type it
  returned, so a scope lookup could search a differently named scope than the
  same lookup made from the matrix dialog and report a station as having no
  stored color model. All five now call one `color_scope_model_type()`. The
  model-directory lookups in `build_model_variant()` and `load_model_identity()`
  deliberately keep their own copy: they resolve filesystem paths rather than a
  color scope, and lowercasing a directory name is not theirs to do.
- Three symlink guards could never fire, because they tested a path that had
  already been through `resolve()`, which follows the link. They read as
  protection while protecting nothing. The lock helper now checks before
  resolving, where a link is still visible, and the redundant post-resolve test
  in `artifact_ref()` is gone.
- The acceptance gate and the release builder compared bundle values that had
  been stripped and lowercased when the bundle was built against raw caller and
  report values, so a target differing only in whitespace or letter case was
  reported as a mismatched bundle. Both sides are now normalized identically.
- `export_backup_zip()` archived the manifest lock directory. Each file there
  carries one zero-information byte, and on Windows a lock held by another
  process makes it unreadable, which aborted an otherwise valid backup.
  `locks/` is now skipped alongside `backups/`.
- A matrix combination in which every sample failed was publishable. Only the
  combination-level `error` field was checked, but the inference service turns
  each per-image failure into an ERROR outcome and carries on, so the realistic
  failure shape is `error: ""` alongside `errors: 250` and four zeroed confusion
  counts. A release could therefore bind itself to evidence in which nothing was
  ever decided. Publishing now also refuses a combination carrying any per-sample
  error or no decided samples at all.
- Acceptance color discovery offered stored color models without checking they
  can be loaded, so an unusable one was selectable and only failed after every
  image of its combination had been inferred — two of them wasted 500 inferences
  in one run and produced two all-ERROR combinations. A model the stats checker
  cannot load is now reported as a `ColorVariantExclusion` naming the missing
  statistic. Validation runs the real loader rather than re-listing the keys it
  needs, because a separate schema check is free to drift from the loader and
  then a model passes validation and still fails at inference. Candidate
  *status* is deliberately not an exclusion criterion: an INCOMPLETE
  recalibration can still hold usable statistics for the colors it did finish.
- The test suite could publish into live station data. Workspace discovery walks
  *upwards* for `workspace.yaml`, so a pytest `--basetemp` inside the workspace
  resolves a test's own `tmp_path` to the real station data, and code that
  rediscovers paths from a caller-supplied root — as the release builder does
  from `models_root.parent` — writes production evidence. A stub color model
  reached the real profile store this way and was offered as an acceptance
  variant. Two guards now cover this. The suite refuses to start when
  `--basetemp` resolves inside a workspace, which is the whole mechanism and is
  an easy mistake here because this workspace keeps its scratch directories in
  `.tmp/`, inside the workspace. As a backstop for any other route, an autouse
  fixture fails the individual test that creates an entry in a live
  station-data directory, instead of leaving it to be traced weeks later from a
  manifest's recorded source path.
- Every inference outcome cleared and refilled the whole acceptance sample list,
  so the cost of watching a run grew with the square of its length: a few
  hundred station images discarded tens of thousands of rows to show the same
  list back. An outcome can only change its own row and never the order,
  because the visible order follows the manifest, so one row is now repainted in
  place. The full rebuild is still used for the one case a repaint cannot
  express — a new verdict that moves the record in or out of the active filter,
  which shifts every row after it.

- Independent model acceptance workspace with reusable human truth, immutable
  snapshots, backup export, FP/FN metrics and YOLO × color combination tests.
- Versioned inspection-component catalog and atomic inspection releases for
  YOLO, Anomalib, fusion and full Stats Color profiles, including guarded
  activation and complete-combination rollback.
- Five-color Stats Color baseline rebuilding from confirmed OK evidence with
  train/holdout separation, HSV/Lab drift review and immutable candidates.
- Conservative cross-class duplicate-box handling after color verification,
  with report-only/suppress modes, position-check fail-closed protection,
  raw/effective result traceability, GUI evidence overlays and a read-only
  historical replay audit tool.
- Role-based production documentation:
  - `docs/manuals/OPERATOR_MANUAL.md` for daily inspection, history, Excel, review,
    retraining and escalation;
  - `docs/manuals/ENGINEERING_MANUAL.md` for configuration, position gates, deployment,
    SQLite recovery, server synchronization and release acceptance.
- PIN-protected full-width engineering settings and in-window retraining
  workspace.
- Inspection-history page with database-backed filters, evidence preview,
  synchronization status and cancellable Excel export.
- Versioned SQLite inspection database, verified backup/restore tooling,
  retention dry-run and production preflight.
- Local-first company-server synchronization outbox with idempotency,
  revisions, retry leases and dead-letter administration.
- Explicit per-job position-retraining and post-gate activation controls.

- Documentation for the local `yolo_anomalib` conda environment, fusion
  inference usage, and model-level color checker overrides.

- **Path Security Validation Module** (`core/security.py`)
  - `PathValidator` class for preventing directory traversal attacks
  - Global `path_validator` instance for project-wide use
  - Support for multiple allowed root directories
  - Symlink resolution and validation
  - Comprehensive test suite (12/13 tests passing, 1 skipped on Windows)

- Cable1/A's auto-trigger gate is tuned in `models/Cable1/A/auto_trigger.yaml`:
  `appear_frames` 3 → 2, `stable_frames` 6 → 3, `inspection_cooldown_ms`
  500 → 250. Trigger latency is `(appear_frames + 1 + stable_frames) x frame
  interval`, and this station's camera measures 67 ms per frame (21 ms
  exposure plus ~46 ms readout of a 6.29 MB Bayer frame at Gigabit line rate),
  so the gate was ten frames of it. Measured end to end from the application
  log: **480 ms median on 2026-09-10 against 345 ms on 2026-09-21**, n=23 and
  n=16.

  The per-frame quality bars (`motion_threshold`, `sharpness_threshold`) are
  deliberately untouched. They decide *whether* a frame is acceptable, not how
  fast the trigger fires, and tightening them without measuring a real board
  risks a gate that never fires -- a stopped line rather than a slow one. The
  calibrated `product_area_threshold` (46712) is preserved: the built-in
  default of 5000 is below this station's empty-stage contour area of ~7900,
  so losing it would make an empty fixture read as a product.

  `stable_frames` is the one to revert first if blurred captures appear.

- Recorded here because the next person will have the same idea: routing the
  production letterbox's `INTER_AREA` downscale through OpenCL was tried and
  **reverted**. It measured a 24 ms saving in a microbenchmark that
  interleaved model inference between letterbox calls -- which evicts the
  frame from CPU cache. Production does not do that: capture, Bayer convert
  and letterbox run back to back, so the frame is already hot. Against 82
  inspection records after the change and 14 before, `inference_time` did not
  improve and ran ~3 ms slower. The lesson is about the measurement, not the
  API: a microbenchmark's "realistic conditions" have to mirror the real call
  order, or it will prove a saving that does not exist.

- **Security Tests** (`tests/test_security.py`)
  - Directory traversal attack prevention tests
  - Path validation boundary tests
  - Global validator integration tests
  - Multiple allowed roots scenario tests

### Changed
- The black shortcut, the yellow shortcut, and the main scoring path in
  `StatsColorChecker` now judge the same center crop. They previously used
  three different crops, so the three decisions could legitimately disagree
  about an elongated region.
- The hue and S/V gates for red, orange, and green moved from module constants
  into `ColorDecisionTuning`, so a product can retune them through
  `color_decision_tuning` in its `config.yaml`. The values were one product's
  calibration hard-coded in the matcher, which contradicted the module's own
  documented contract that threshold changes never require a code release.
  Defaults are unchanged.
- Consolidated engineering version operations into component, candidate,
  validation and deployment views; UI metrics now use 誤殺／漏檢 terminology.
- Acceptance color crops now use the processed-image coordinate space emitted
  by inference. Earlier `stats-robust-v1` candidates are retained for audit but
  marked incompatible; new candidates use `stats-robust-v2`.
- Release timestamps are stored as ISO 8601 UTC and rendered in the station's
  local timezone instead of displaying raw UTC wall time.
- Renamed the existing model IoU control to `YOLO NMS IoU (same-class)` and
  added separately scoped duplicate IoU/geometry controls under model settings.
- Removed unused legacy GUI panel builders and the superseded ad-hoc performance
  benchmark; retained the current GUI, packaging and camera compatibility
  entrypoints.
- Replaced the historical project progress file as a calibration record with
  `docs/records/CALIBRATION_CHANGE_LOG.md`, and moved historical evidence under
  `docs/archive/`.
- Retraining is opened from `工程設定 > 模型補訓`; legacy documentation that
  pointed to the File menu has been corrected.
- Position validation runs only when explicitly selected for the current
  retraining job. Position choices are intentionally not persisted.
- Result reporting uses `inspection_records.sqlite3` as the searchable source
  and GUI-filtered Excel snapshots instead of one fixed workbook.

- Fusion inference and color override handling are documented as model-level
  pipeline behavior, including the fallback behavior when Anomalib or PyYAML is
  unavailable.

- **`core/config.py`**: Integrated path security validation
  - Added path validation in `DetectionConfig.from_yaml()`
  - Prevents loading configs from untrusted external paths
  - Graceful fallback if security module unavailable

- **`main.py`**: Enhanced CLI security
  - Added security validation for `--image` parameter
  - Prevents image loading from untrusted paths
  - Improved error messages for path validation failures

- **`requirements.txt`**: Updated to complete dependency list
  - Expanded from simple `-e .` to 342 lines of pinned dependencies
  - Generated using `pip-compile` from `pyproject.toml`
  - Ensures reproducible installations across environments

### Security
- **防止目錄遍歷攻擊** (Directory Traversal Protection)
  - Blocks paths containing `..` sequences
  - Validates paths are within allowed root directories
  - Protects configuration files, model weights, and input images

- **YAML 安全載入** (Safe YAML Loading)
  - All YAML loading uses `yaml.safe_load()`
  - Verified in: `core/config.py`, `core/services/model_manager.py`, `core/detection_system.py`
  - Prevents arbitrary code execution via malicious YAML files

- **白名單式路徑控制** (Whitelist-based Path Access)
  - Only allows access to predefined project directories
  - Default allowed roots: project root, models directory, Result directory
  - Configurable for different deployment scenarios

## [1.1.0] - 2026-08-13

### Added
- Explicit `status` field on `ColorCheckResult` / the serialized `color_check`
  payload (`evaluated`, `no_detections`), and on `count_check` /
  `position_check` results (`expected_items_lookup_failed`,
  `position_config_lookup_failed`), so downstream consumers can tell a check
  that actually ran from one that could not, instead of reading an unrelated
  FAIL as a pass.
- Shared color-failure classification (`classify_color_check_failure` in
  `core/services/results/customer_message.py`) distinguishing a color
  **mismatch** (wrong color detected) from **low confidence** (right color,
  score below its own threshold), with matching wording reused across the
  customer-facing message, the GUI detail panel and the ASCII image overlay,
  plus new `color_mismatch` / `color_low_confidence` translation strings
  (EN/ZH).
- `ColorQCEnhanced.apply_runtime_configuration()` /
  `reset_runtime_configuration()` and the equivalent `StatsColorChecker`
  methods, which replace (rather than merge) the active thresholds/rules in a
  single validated, all-or-nothing call.
- Expanded pipeline and color-checker test coverage for the new fail-closed
  paths (`tests/test_pipeline_steps.py`,
  `tests/test_color_checker_service.py`).

### Changed
- Color check on a frame with zero detections now fails closed
  (`status=no_detections`) instead of estimating a verdict from the full-frame
  background.
- `ColorCheckerService` reapplies the complete runtime configuration (default
  threshold, overrides, rules) on every invocation, including calls that
  supply none, so a checker instance cached across products can no longer
  carry a previous product's tuning into the next inspection.
- Color-check failure text throughout the GUI and customer message now states
  whether the color was mismatched or just under-confident, instead of
  naming only the detected class.

### Fixed
- Count check and position check no longer silently pass when their
  configuration lookup fails (unreadable expected-items or position-enable
  config); both now fail closed and record why, and `finalize_status` carries
  that verdict through instead of re-deriving a false PASS from the absence of
  a signal.
- Color check candidate lookup failures now respect `color_fail_closed`
  instead of silently falling back to an unrestricted color vocabulary.
- `apply_threshold_overrides`, `apply_color_rules_overrides` and
  `set_default_threshold` now raise on invalid values instead of silently
  discarding them.

## [0.1.0] - 2026-01-06

### 初始版本功能 (Initial Release Features)

#### Core Functionality
- **YOLO11 物件偵測** (Object Detection)
  - Integration with Ultralytics YOLO11
  - Support for custom trained models
  - Confidence and IoU threshold configuration
  - Model caching with LRU eviction (3 models default)
  - GPU warmup for reduced first-frame latency

- **Anomalib 異常檢測** (Anomaly Detection)
  - PatchCore, PaDiM, STFPM, DRAEM support
  - Pixel-level and image-level anomaly detection
  - Heatmap generation and visualization
  - Configurable anomaly thresholds

- **位置驗證** (Position Validation)
  - Expected position checking for detected objects
  - Absolute (pixel) and relative (percentage) tolerance
  - Support for multiple products and areas
  - Auto-generation of position configs from training data

- **顏色檢測** (Color Detection)
  - Statistical color checking for LED components
  - HSV-based color classification
  - Support for multiple color targets per product
  - Color sequence validation for cable products

#### Interfaces
- **命令列介面** (CLI)
  - Interactive mode for product/area selection
'  - Single-shot inference mode with arguments
  - Batch processing support
  - Configurable output formats (Excel, JSON, images)

- **圖形介面** (PyQt5 GUI)
  - Live camera preview
  - Model hot-swapping
  - Real-time inference visualization
  - Results logging and export
  - Multi-threading for responsive UI

#### Industrial Camera Support
- **海康威視 MVS SDK 整合**
  - Automatic device enumeration
  - Exposure and gain control
  - Image acquisition with timeout
  - ROI (Region of Interest) support

#### Pipeline Architecture
- **Modular Step System**
  - Registry-based step loading
  - Configurable pipeline per model
  - Built-in steps: color_check, count_check, sequence_check, position_validation
  - Easy custom step development

#### Quality & Development
- **測試套件** (Test Suite)
  - 52 comprehensive tests
  - Unit, integration, and E2E test coverage
  - Mock camera support for CI environments
  - Performance and robustness tests

- **程式碼品質工具** (Code Quality Tools)
  - Ruff for linting
  - MyPy for type checking  
  - Pytest with coverage reporting
  - Pre-commit hooks configuration

#### Documentation
- **README.md**: 371-line comprehensive project documentation
- **docs/architecture/TECH_GUIDE.md**: 1153-line deep-dive technical guide (JR→SR level)
- **docs/architecture/MODULE_ARCHITECTURE.md**: Architecture diagrams and design patterns
- **config.example.yaml**: Full configuration template with comments

#### Configuration & Flexibility
- **多產品/多站別支援** (Multi-product/Multi-area Support)
  - Hierarchical model organization: `models/{product}/{area}/{type}/`
  - Per-model configuration files
  - Dynamic model loading based on product/area selection

- **靈活的配置系統** (Flexible Configuration)
  - YAML-based global and model-specific configs
  - Environment variable support via `python-dotenv`
  - Pydantic schema validation
  - Hot-reload capabilities

#### Results Management
- **Excel 報表輸出** (Excel Reports)
  - Detailed detection results with timestamps
  - Pass/Fail status per item
  - Color check results
  - Position validation results
  - Anomaly scores and heatmaps

- **影像標註與保存** (Image Annotation)
  - Bounding box visualization
  - Confidence score labels
  - Color-coded pass/fail indicators
  - Original and processed image pairs

---

## Migration Guide

### From Pre-0.1.0 Development Versions

If you're upgrading from an early development version:

1. **Update Dependencies**:
   ```bash
   pip install -r requirements.txt --upgrade
   ```

2. **Review Configuration**:
   - Compare your `config.yaml` with `config.example.yaml`
   - Add any new required fields (especially security-related)

3. **Test Path Validation**:
   - Ensure your model paths, output directories are within project root
   - Or configure custom allowed roots if needed

4. **Run Tests**:
   ```bash
   pytest -v
   ```

---

## Roadmap

### Unscheduled
- [ ] TensorRT INT8 quantization support
- [ ] Docker deployment guide and Dockerfile
- [ ] REST API service mode
- [ ] Calibration wizard for new cameras
- [ ] Performance profiling dashboard

### Under Consideration
- [ ] Support for additional anomaly models (FastFlow, Reverse Distillation)
- [ ] Multi-camera orchestration
- [ ] Cloud model repository integration
- [ ] Automated retraining pipeline
- [ ] Web-based configuration interface

---

## Contributors

- **DioWang** - Initial development and architecture
- **AI Assistant** - Documentation, testing, and security enhancements

---

## License

Proprietary License - Unauthorized distribution or use is prohibited.

---

## Acknowledgments

This project uses the following open-source packages:
- [Ultralytics YOLO](https://github.com/ultralytics/ultralytics)
- [Anomalib](https://github.com/openvinotoolkit/anomalib)
- [PyTorch](https://pytorch.org/)
- [PyTorch Lightning](https://lightning.ai/)
- [PyQt5](https://www.riverbankcomputing.com/software/pyqt/)

# 발표 슬라이드 생성기: "Where Does a Weight Edit Write?"

12-05 발표용 HTML 슬라이드(한 장짜리 페이지)와 한국어 발표 스크립트를 만든다. 사용자 지시(12-05 02:3x): 실험 표가 차면 논문 대신 발표 슬라이드를 만들고 11:00 KST까지 퀄리티를 높인다.

- `python3 build.py`: `index.html`(슬라이드)과 `script.md`(스크립트)를 쓴다. IBM Plex 글꼴을 `/home/penguin/profile-site/slides/fonts`에서 읽어 쓰는 글자만 남겨 넣는다(fonttools, brotli 필요).
- `check.py`: Playwright로 모든 장을 클릭 단계마다 찍어 `/home/penguin/Flexible_WSP/logs/slides_shots/`에 두고, 글자 겹침과 무대 밖 글자를 보고한다. penguin에서는 Chromium `/snap/bin/chromium`을 쓴다.
- `slides_a.py`, `slides_b.py`: 장마다 `S(id, title, body, steps, cite, fn, css)` 한 번. `notes.py`: 장별 스크립트(`[클릭]` 수 = 장의 클릭 단계 수).
- `data_gscale.json`: 쌓기 장(13, 14)이 읽는 `1.0/tools/gscale_read.py` 출력의 사본. 새 결과가 나오면 바꿔 넣고 다시 빌드한다.
- 엔진(`engine.css`, `engine.js`, `parts.py`)은 minjunjee/profile-site의 `tools/slides-world-models-understand`에서 가져왔다.
- 숫자 출처는 장마다 각주에 적었다. 모두 `records/`와 실행 `result.json`에서 가져왔다.

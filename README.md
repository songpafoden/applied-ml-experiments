# Applied ML Experiments

추천 시스템과 자연어 처리 실습 코드입니다.

## 음악 추천

[추천 코드](music-recommendation/recommend.py)는 오디오 특성 유사도, 플레이리스트 기반 유사도, 의사결정나무의 인기도 분류를 결합하는 팀 프로젝트의 프로토타입입니다. 화면에 출력되는 분류 정확도는 인기도 분류 지표입니다.

- 의존성: pandas, NumPy, scikit-learn, SciPy
- 입력: `archive/high_popularity_spotify_data.csv`, `archive/low_popularity_spotify_data.csv`
- 두 CSV를 준비한 뒤 `music-recommendation`에서 `python recommend.py`를 실행합니다. 데이터는 저장소에 포함되어 있지 않습니다.

## NLP 실험

- [CommonLit 가독성 예측](nlp/commonlit_readability.ipynb): 문장 특성과 Ridge/Lasso, TF-IDF와 LightGBM을 비교하는 코드입니다.
- [재난 트윗 분류](nlp/disaster_tweets.ipynb): TF-IDF 기반 분류기와 DistilBERT 학습을 구성하고 F1 및 혼동 행렬을 계산하는 코드입니다.

노트북은 Kaggle 입력 경로를 사용합니다. 실행 환경에 맞게 데이터 경로를 지정해야 합니다. 원본 노트북에 저장된 실행 결과가 없어 이 저장소에는 점수를 기재하지 않았습니다.

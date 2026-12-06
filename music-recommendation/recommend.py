import pandas as pd
import numpy as np
import os
import sys
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics.pairwise import cosine_similarity
from scipy.spatial.distance import cosine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

# --- 1. 데이터 로드 및 전처리 (수정됨) ---
BASE_PATH = "archive" 
HIGH_POP_FILE = "high_popularity_spotify_data.csv"
LOW_POP_FILE = "low_popularity_spotify_data.csv"

# 오디오 속성 열 정의
FEATURE_COLS = ['danceability', 'energy', 'tempo', 'valence', 'loudness', 
                'acousticness', 'instrumentalness', 'speechiness'] 

try:
    df_high = pd.read_csv(os.path.join(BASE_PATH, HIGH_POP_FILE), encoding='utf-8')
    df_low = pd.read_csv(os.path.join(BASE_PATH, LOW_POP_FILE), encoding='utf-8')
    
    df_high['is_popular'] = 1 
    df_low['is_popular'] = 0  
    
    df_full = pd.concat([df_high, df_low], ignore_index=True)
    df = df_full.drop_duplicates(subset=['track_id'])

    # 실제 데이터셋에서 필요한 열이 누락된 경우도 확인
    if 'track_name' not in df.columns or 'track_artist' not in df.columns or 'playlist_name' not in df.columns:
        print("\n⛔ 치명적 오류: 데이터셋에 'track_name', 'track_artist', 'playlist_name' 중 필수 열이 누락되었습니다.")
        sys.exit(1) # 프로그램 종료
    
except FileNotFoundError:
    print(f"\n⛔ 치명적 오류: 파일을 찾을 수 없습니다. '{os.path.abspath(BASE_PATH)}'에 {HIGH_POP_FILE}와 {LOW_POP_FILE}을(를) 확인하세요.")
    sys.exit(1) # 프로그램 종료

# 데이터셋에 존재하는 오디오 속성만 사용
FEATURE_COLS = [col for col in FEATURE_COLS if col in df.columns]

# 정규화 (MinMax Scaling: 0과 1 사이로 변환)
scaler = MinMaxScaler()
df[FEATURE_COLS] = scaler.fit_transform(df[FEATURE_COLS])
print("✅ 데이터 로드 및 정규화 완료.")

# --- 2. 분류 모델 (Classification) 훈련 ---
X = df[FEATURE_COLS]
y = df['is_popular']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
dt_model = DecisionTreeClassifier(max_depth=5)
dt_model.fit(X_train, y_train)

y_pred = dt_model.predict(X_test)
print(f"✅ Decision Tree 모델 훈련 완료. 정확도: {accuracy_score(y_test, y_pred):.4f}")

# --- 3. 사용자 대화형 프로필 생성 ---
def get_user_interactive_profile(df):
    """사용자와의 대화를 통해 선호도 벡터를 구성하고 정규화합니다."""
    
    feature_prompts = {
        'danceability': "1. 춤추기 적합한 정도 (0:느림/발라드 ~ 10:댄스/팝): ",
        'energy': "2. 활기차고 신나는 정도 (0:차분함 ~ 10:격렬함): ",
        'valence': "3. 긍정적이고 밝은 분위기 (0:슬픔/우울 ~ 10:행복/명랑): ",
        'loudness': "4. 소리 크기/강렬함 (0:조용함 ~ 10:매우 큼): ",
        'acousticness': "5. 어쿠스틱(비전기적) 악기 사용 정도 (0:전자음 ~ 10:어쿠스틱): ",
        'instrumentalness': "6. 보컬이 없는 연주곡일 확률 (0:보컬 많음 ~ 10:보컬 없음): ",
        'speechiness': "7. 말하는 부분이 많은 정도 (0:노래 ~ 10:랩/스포큰 워드): ",
    }
    
    user_inputs = {}
    print("\n--- 📝 사용자 취향 프로필 설문 (0부터 10점 만점) ---")
    
    for feature, prompt in feature_prompts.items():
        if feature not in FEATURE_COLS: continue
        while True:
            try:
                score = input(prompt)
                score = int(score)
                if 0 <= score <= 10:
                    user_inputs[feature] = score / 10.0
                    break
                else:
                    print("⛔ 0부터 10 사이의 점수를 입력해주세요.")
            except ValueError:
                print("⛔ 유효한 숫자를 입력해주세요.")

    if 'tempo' in FEATURE_COLS:
        user_inputs['tempo'] = np.mean(list(user_inputs.values())) 

    target_profile_df = pd.DataFrame([user_inputs])
    user_profile_normalized = scaler.transform(target_profile_df[FEATURE_COLS])[0]
    
    return user_profile_normalized


# --- 4. 하이브리드 시스템 함수들 (생략) ---

def get_content_based_scores(df, user_profile_vector):
    """사용자 프로필 벡터와 모든 후보 곡의 유사도를 계산합니다."""
    candidate_tracks_df = df.drop_duplicates(subset=['track_id']).copy()
    candidate_features = candidate_tracks_df[FEATURE_COLS].values
    
    similarities = 1 - np.apply_along_axis(lambda x: cosine(user_profile_vector, x), 1, candidate_features)
    
    content_scores = pd.Series(similarities, index=candidate_tracks_df['track_id'])
    return content_scores

def get_proxy_playlist_tracks(df, user_profile_vector):
    """사용자 프로필과 가장 유사한 기존 Playlist를 찾아 그 Playlist의 트랙 목록을 반환합니다."""
    playlist_profiles = df.groupby('playlist_name')[FEATURE_COLS].mean()
    min_distance = float('inf')
    closest_playlist_name = None
    
    for name, profile in playlist_profiles.iterrows():
        distance = cosine(user_profile_vector, profile.values)
        if distance < min_distance:
            min_distance = distance
            closest_playlist_name = name
    
    if closest_playlist_name:
        print(f"   -> 가장 유사한 프록시 Playlist: '{closest_playlist_name}' (거리: {min_distance:.4f})")
        return df[df['playlist_name'] == closest_playlist_name]['track_id'].tolist()
    return []

def get_collaborative_based_scores(df, favorite_tracks, k=3):
    """프록시 Playlist의 트랙 목록을 기반으로 협업 점수를 계산합니다."""
    df_interaction = df[['playlist_name', 'track_id']].drop_duplicates()
    interaction_matrix = df_interaction.pivot_table(
        index='playlist_name', columns='track_id', aggfunc='size', fill_value=0
    )
    interaction_matrix[interaction_matrix > 0] = 1

    user_row = pd.Series(0, index=interaction_matrix.columns)
    user_row[user_row.index.isin(favorite_tracks)] = 1
    temp_matrix = pd.concat([pd.DataFrame([user_row], index=['USER_PROXY']), interaction_matrix])
    user_similarity = cosine_similarity(temp_matrix)
    user_similarity_df = pd.DataFrame(user_similarity, index=temp_matrix.index, columns=temp_matrix.index)

    similar_playlists = (
        user_similarity_df.loc['USER_PROXY'].sort_values(ascending=False).iloc[1:k+1] 
    )

    if similar_playlists.empty:
        return pd.Series({})

    cf_recommendation_sum = interaction_matrix.loc[similar_playlists.index].sum(axis=0)
    cf_scores = cf_recommendation_sum.drop(favorite_tracks, errors='ignore')

    if not cf_scores.empty and cf_scores.max() > 0:
        cf_scores = cf_scores / cf_scores.max()
    return cf_scores

def get_hybrid_recommendation(df, user_profile, dt_model, top_n=5, wc=0.5, wcf=0.3, wdt=0.2):
    """
    3가지 점수(Content-Based, Collaborative Filtering, Decision Tree)를 결합하여 최종 추천 목록 생성
    """
    print(f"\n--- 💡 사용자 대화 기반 하이브리드 추천 시작 (3가지 점수 결합) ---")

    # 1. 콘텐츠 기반 점수 획득
    content_scores = get_content_based_scores(df, user_profile)
    print(f"   -> 콘텐츠 기반 점수 계산 완료. 후보 {len(content_scores)}개")

    # 2. 협업 필터링을 위한 '프록시 트랙' 목록 확보
    proxy_tracks = get_proxy_playlist_tracks(df, user_profile)
    
    # 3. 협업 기반 점수 획득
    cf_scores = get_collaborative_based_scores(df, proxy_tracks)
    print(f"   -> 협업 기반 점수 계산 완료. 후보 {len(cf_scores)}개")
    
    # 4. 분류 모델 예측 점수 획득
    candidate_tracks_df = df.drop_duplicates(subset=['track_id']).copy().set_index('track_id')
    candidate_features = candidate_tracks_df[FEATURE_COLS]
    dt_probs = dt_model.predict_proba(candidate_features)[:, 1]
    dt_scores = pd.Series(dt_probs, index=candidate_tracks_df.index)
    print(f"   -> 분류 모델 예측 점수 계산 완료. 후보 {len(dt_scores)}개")

    # 5. 모든 점수 통합 및 정렬
    combined_scores = pd.DataFrame({
        'content_score': content_scores,
        'cf_score': cf_scores,
        'dt_score': dt_scores
    }).fillna(0)

    # 6. 하이브리드 점수 계산 (3가지 가중 평균)
    combined_scores['final_score'] = (wc * combined_scores['content_score']) + \
                                     (wcf * combined_scores['cf_score']) + \
                                     (wdt * combined_scores['dt_score'])

    # 7. 최종 추천 목록
    final_recommendations = combined_scores.sort_values('final_score', ascending=False).head(top_n)

    # 트랙 이름과 아티스트 정보 추가
    if 'track_name' in df.columns and 'track_artist' in df.columns:
        track_info = df[['track_id', 'track_name', 'track_artist']].drop_duplicates().set_index('track_id')
        final_recommendations = final_recommendations.merge(track_info, left_index=True, right_index=True, how='left')

    return final_recommendations

# --- 실행 및 결과 출력 ---

# 1. 사용자로부터 직접 취향 프로필 입력 받기
USER_PROFILE_VECTOR = get_user_interactive_profile(df)

# 2. 하이브리드 추천 실행 설정
WC_WEIGHT = 0.5  # 콘텐츠 기반 가중치
WCF_WEIGHT = 0.3 # 협업 기반 가중치
WDT_WEIGHT = 0.2 # Decision Tree 예측 가중치 
TOP_N_RECS = 5   # 상위 5개 추천

final_results = get_hybrid_recommendation(
    df, USER_PROFILE_VECTOR, dt_model, TOP_N_RECS, WC_WEIGHT, WCF_WEIGHT, WDT_WEIGHT
)

print("\n==============================================================================================================")
print(f"✅ 최종 하이브리드 추천 결과 (대화형 프로필 기반)")
print(f"  (Content {WC_WEIGHT} + Collaborative {WCF_WEIGHT} + Classification {WDT_WEIGHT})")
print("==============================================================================================================")
print(final_results)
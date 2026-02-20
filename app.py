import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans

# -------------------------
# Streamlit page config
# -------------------------
st.set_page_config(page_title="Instagram Recommendation System", layout="wide")
st.title("📱 Instagram Recommendation System")
st.markdown("AI-powered content recommendation based on user activity and engagement.")

# -------------------------
# Load CSV (same folder)
# -------------------------
df = pd.read_csv("instagram_usage_lifestyle.csv")

# -------------------------
# Features for recommendation
# -------------------------
features = [
    'daily_active_minutes_instagram',
    'reels_watched_per_day',
    'likes_given_per_day',
    'comments_written_per_day',
    'user_engagement_score'
]

df_model = df[['user_id'] + features + ['content_type_preference', 'preferred_content_theme']].copy()

# -------------------------
# Scale features
# -------------------------
scaler = StandardScaler()
scaled_features = scaler.fit_transform(df_model[features])

# -------------------------
# Cluster users
# -------------------------
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
df_model['user_cluster'] = kmeans.fit_predict(scaled_features)

# -------------------------
# Sidebar: User input
# -------------------------
st.sidebar.header("User Input")
user_id = st.sidebar.number_input(
    "Enter User ID",
    min_value=int(df_model['user_id'].min()),
    max_value=int(df_model['user_id'].max()),
    value=int(df_model['user_id'].iloc[0])
)

# -------------------------
# Recommendation logic
# -------------------------
if st.sidebar.button("Recommend Content"):
    if user_id in df_model['user_id'].values:
        user_index = df_model[df_model['user_id'] == user_id].index[0]
        user_vector = scaled_features[user_index].reshape(1, -1)

        # Compute similarity
        similarity_scores = cosine_similarity(user_vector, scaled_features).flatten()
        similar_indices = similarity_scores.argsort()[-6:-1][::-1]
        similar_users = df_model.iloc[similar_indices]

        # -------------------------
        # Display results
        # -------------------------
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("📊 User Cluster")
            st.success(f"Cluster: {df_model.loc[user_index, 'user_cluster']}")
        with col2:
            st.subheader("👥 Similar Users Found")
            st.info(f"{len(similar_users)} similar users identified")

        st.divider()
        col3, col4 = st.columns(2)
        with col3:
            st.subheader("🎬 Recommended Content Types")
            st.bar_chart(similar_users['content_type_preference'].value_counts())
        with col4:
            st.subheader("🎯 Recommended Themes")
            st.bar_chart(similar_users['preferred_content_theme'].value_counts())

    else:
        st.error("❌ User ID not found")

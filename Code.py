import pandas as pd

# 1. Load the Data
# Ensure the files are in your current directory
df_movies = pd.read_csv('movies.csv')
df_ratings = pd.read_csv('ratings.csv')

# 2. Inspect the Data
print(f"Movies Loaded: {df_movies.shape[0]}")
print(f"Ratings Loaded: {df_ratings.shape[0]}")

# 3. Clean and Merge
# We only need userId, movieId, and rating for the model
df_ratings = df_ratings[['userId', 'movieId', 'rating']]

#  Merging movie titles into the ratings just to see what we are looking at
merged_data = pd.merge(df_ratings, df_movies[['movieId', 'title']], on='movieId')

print("\n--- Sample Data ---")
print(merged_data.head())

# 1. Create the Pivot Table
# This transforms the list into a grid
user_movie_matrix = df_ratings.pivot(index='userId', columns='movieId', values='rating')

# 2. Fill NaN with 0
# We treat unrated movies as 0 (for the sake of vector math)
user_movie_matrix = user_movie_matrix.fillna(0)

# 3. Inspect the Matrix
print(f"Matrix Shape: {user_movie_matrix.shape}")
print("(Rows = Users, Columns = Movies)")
print("\n--- First 5 Users and first 10 Movies ---")
print(user_movie_matrix.iloc[:5, :10])

from sklearn.metrics.pairwise import cosine_similarity

# 1. Calculate Cosine Similarity
# This computes the similarity between every pair of rows (users)
user_similarity = cosine_similarity(user_movie_matrix)

# 2. Convert to DataFrame for readability
# Rows = User IDs, Columns = User IDs
user_sim_df = pd.DataFrame(user_similarity, 
                           index=user_movie_matrix.index, 
                           columns=user_movie_matrix.index)

# 3. Inspect the Similarity Matrix
print(f"Similarity Matrix Shape: {user_sim_df.shape}")
print("\n--- Similarity Scores (First 5 Users) ---")
print(user_sim_df.iloc[:5, :5])

def get_recommendations(target_user_id, num_recommendations=5):
    
    # 1. Get the row for the target user from the similarity matrix
    # We drop the user themselves because similarity is 1.0 (useless)
    similar_users = user_sim_df[target_user_id].drop(target_user_id).sort_values(ascending=False)
    
    # We just look at the Top 10 most similar users (to keep it fast)
    top_similar_users = similar_users.head(10)
    
    # 2. Get the movies these similar users rated
    # We only care about movies the similar users have actually rated
    similar_user_ids = top_similar_users.index
    similar_users_ratings = user_movie_matrix.loc[similar_user_ids]
    
    # 3. Calculate a "Recommendation Score"
    # Score = (Similarity * Rating)
    # We iterate through the top similar users and weight their ratings
    movie_scores = {}
    
    for similar_user in top_similar_users.index:
        similarity_score = top_similar_users[similar_user]
        
        # Get movies this user rated highly (e.g., > 3 stars)
        user_ratings = similar_users_ratings.loc[similar_user]
        liked_movies = user_ratings[user_ratings > 0] # strictly rated movies
        
        for movie_id, rating in liked_movies.items():
            if movie_id not in movie_scores:
                movie_scores[movie_id] = 0
            # Add to the score: Similarity * Rating
            movie_scores[movie_id] += similarity_score * rating
            
    # 4. Convert to DataFrame and Sort
    recommendations = pd.DataFrame.from_dict(movie_scores, orient='index', columns=['score'])
    
    # 5. Filter out movies the Target User has already seen
    # Get movies target user has rated
    seen_movies = user_movie_matrix.loc[target_user_id]
    seen_movies = seen_movies[seen_movies > 0].index
    
    # Drop seen movies from recommendations
    recommendations = recommendations.drop(index=seen_movies, errors='ignore')
    
    # 6. Sort by score and get titles
    top_recs = recommendations.sort_values('score', ascending=False).head(num_recommendations)
    
    # Merge with movie titles so we can read them!
    top_recs = top_recs.merge(df_movies[['movieId', 'title', 'genres']], 
                              left_index=True, 
                              right_on='movieId')
    
    return top_recs[['title', 'genres', 'score']]

# --- TEST THE FUNCTION ---
#  Getting recommendations for User 1
print("--- Recommendations for User 1 ---")
recs = get_recommendations(target_user_id=1, num_recommendations=5)
print(recs)

from sklearn.model_selection import train_test_split

# 1. Split the Data
# We hide 20% of the ratings to test if our model can 'guess' them
train_data, test_data = train_test_split(df_ratings, test_size=0.2, random_state=42)

# 2. Re-build the Matrix using ONLY Training Data
# This ensures the model hasn't 'seen' the test answers
train_matrix = train_data.pivot(index='userId', columns='movieId', values='rating').fillna(0)
train_sim = cosine_similarity(train_matrix)
train_sim_df = pd.DataFrame(train_sim, index=train_matrix.index, columns=train_matrix.index)

# 3. Define the Evaluation Function
def evaluate_precision(user_id, k=5):
    
    # We consider "Relevant" if they rated it > 3.5
    user_test_ratings = test_data[test_data['userId'] == user_id]
    relevant_movies = user_test_ratings[user_test_ratings['rating'] >= 4.0]['movieId'].values
    
    if len(relevant_movies) == 0:
        return 0  # Ignore users with no good ratings in test set
        
    # B. Get Recommendations (using our Training Matrix)
    # (Simplified version of our previous function for speed)
    try:
        # Find similar users
        sim_scores = train_sim_df[user_id].sort_values(ascending=False).iloc[1:11]
        
        # Calculate scores
        movie_scores = {}
        for sim_user, similarity in sim_scores.items():
            user_ratings = train_matrix.loc[sim_user]
            for movie_id, rating in user_ratings[user_ratings > 3].items():
                movie_scores[movie_id] = movie_scores.get(movie_id, 0) + (similarity * rating)
                
        # Sort top K
        recs = sorted(movie_scores.items(), key=lambda x: x[1], reverse=True)[:k]
        recommended_movie_ids = [m[0] for m in recs]
        
    except KeyError:
        return 0 # User might not exist in training set
        
    # C. Calculate Precision (How many recommendations were relevant?)
    hits = 0
    for movie_id in recommended_movie_ids:
        if movie_id in relevant_movies:
            hits += 1
            
    return hits / k

# 4. Run Evaluation on a Sample of Users
print("Evaluating Precision@5 on first 20 users...")
precisions = []
for user in df_ratings['userId'].unique()[:20]:
    p = evaluate_precision(user, k=5)
    precisions.append(p)

average_precision = sum(precisions) / len(precisions)

print(f"\nAverage Precision@5: {average_precision:.2f}")
print(f"(This means approx {average_precision*100:.0f}% of recommendations were actually liked by users in the hidden test set.)")

import numpy as np

def evaluate_metrics(user_id, k=5, threshold=3.5):
    # 1. Get Ground Truth (Movies user actually liked in Test Data)
    user_test_ratings = test_data[test_data['userId'] == user_id]
    # We consider "Relevant" if they rated it > threshold (e.g., 4.0)
    relevant_movies = set(user_test_ratings[user_test_ratings['rating'] >= threshold]['movieId'].values)
    
    if len(relevant_movies) == 0:
        return None  # Skip users with no relevant movies in test set
        
    # 2. Get Recommendations (using our Training Matrix)
    try:
        # Get top 20 similar users
        # Note: We use the similarity matrix we built from TRAINING data
        sim_scores = train_sim_df[user_id].sort_values(ascending=False).iloc[1:21]
        
        # Calculate scores for candidate movies
        movie_scores = {}
        for sim_user, similarity in sim_scores.items():
            user_ratings = train_matrix.loc[sim_user]
            
            # Only look at movies the similar user rated highly (> 3.0)
            for movie_id, rating in user_ratings[user_ratings > 3.0].items():
                # Score = Similarity * Rating
                movie_scores[movie_id] = movie_scores.get(movie_id, 0) + (similarity * rating)
                
        # Sort and take top K
        recs = sorted(movie_scores.items(), key=lambda x: x[1], reverse=True)[:k]
        recommended_movie_ids = set([m[0] for m in recs])
        
    except KeyError:
        return None # User might not exist in training set
        
    # 3. Calculate Metrics
    # Intersection: Movies that were recommended AND were actually relevant
    hits = len(recommended_movie_ids.intersection(relevant_movies))
    
    # Precision: Hits / Total Recommended (k)
    precision = hits / k
    
    # Recall: Hits / Total Relevant Movies (Ground Truth)
    recall = hits / len(relevant_movies)
    
    # F1 Score: 2 * (P * R) / (P + R)
    f1 = 0
    if (precision + recall) > 0:
        f1 = 2 * (precision * recall) / (precision + recall)
            
    return precision, recall, f1

# --- RUN EVALUATION ---
print("Evaluating Precision, Recall, and F1 on first 50 users...")

precisions = []
recalls = []
f1_scores = []

# Let's loop through more users (50) to get a stable average
for user in df_ratings['userId'].unique()[:50]:
    metrics = evaluate_metrics(user, k=5, threshold=4.0)
    
    if metrics:
        p, r, f = metrics
        precisions.append(p)
        recalls.append(r)
        f1_scores.append(f)

# Calculate Averages
avg_precision = np.mean(precisions)
avg_recall = np.mean(recalls)
avg_f1 = np.mean(f1_scores)

print(f"\n--- Model Performance (Top-5) ---")
print(f"Precision@5: {avg_precision:.4f}  (How many recommendations were good?)")
print(f"Recall@5:    {avg_recall:.4f}  (How many good movies did we find?)")
print(f"F1-Score@5:  {avg_f1:.4f}  (Balance between Precision and Recall)")

from surprise import SVD
from surprise import Dataset
from surprise import Reader
from surprise.model_selection import train_test_split
from surprise import accuracy

# 1. Prepare Data for Surprise
# Surprise needs specific format: user, item, rating
# We already have this in df_ratings
reader = Reader(rating_scale=(0.5, 5.0)) # Ratings are 0.5 to 5.0
data = Dataset.load_from_df(df_ratings[['userId', 'movieId', 'rating']], reader)

# 2. Split Data (80% Train, 20% Test)
trainset, testset = train_test_split(data, test_size=0.20)

# 3. Initialize and Train SVD
print("Training SVD Model...")
model = SVD()
model.fit(trainset)

# 4. Evaluate on Test Set
print("Evaluating Model...")
predictions = model.test(testset)

# RMSE (Root Mean Squared Error)
# Lower is better! (e.g., 0.90 means our prediction is usually off by 0.9 stars)
accuracy.rmse(predictions)

# 5. Make a Prediction for a Specific User and Movie
# Let's predict what User 1 would rate 'Toy Story' (Movie ID 1)
user_id = 1
movie_id = 1 

pred = model.predict(user_id, movie_id)
print(f"\nPrediction for User {user_id} on Movie {movie_id}:")
print(f"Estimated Rating: {pred.est:.2f} / 5.0")
print(f"Actual Rating (if available): {pred.r_ui}")

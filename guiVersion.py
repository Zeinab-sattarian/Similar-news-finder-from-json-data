import json
import hazm
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt  

def load_json(path):
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)["header"]

def preprocess(text):
    return hazm.Normalizer().normalize(text)

def extract(news_list):
    return [(item['name'], item['description']) for item in news_list]

def find_unique(news_a, news_b, threshold=0.7):
    texts_a = [preprocess(title + ' ' + desc) for title, desc in news_a]
    texts_b = [preprocess(title + ' ' + desc) for title, desc in news_b]

    vec = TfidfVectorizer()
    tfidf = vec.fit_transform(texts_a + texts_b)

    sim = cosine_similarity(tfidf[:len(texts_a)], tfidf[len(texts_a):])


    all_similarities = []

    print("\nSimilarity Summary Table (each Tabnak vs Tansim):")
    for i, sim_row in enumerate(sim):
        for j, s in enumerate(sim_row):
            print(f"Tabnak[{i}] vs Tansim[{j}] --> Similarity: {s:.2f}")
            all_similarities.append(s)

    unique_a = []
    unique_b = []

    print("\n-- Omitted Tabnak News (similar to Tansim, sim >= {:.2f}) --".format(threshold))
    for i in range(len(news_a)):
        similar_found = False
        for j in range(len(news_b)):
            if sim[i][j] >= threshold:
                print(f"[Tabnak {i}] '{news_a[i][0]}' is similar to [Tansim {j}] '{news_b[j][0]}' --> Similarity: {sim[i][j]:.2f}")
                similar_found = True
        if not similar_found:
            unique_a.append(news_a[i])

    print("\n-- Omitted Tansim News (similar to Tabnak, sim >= {:.2f}) --".format(threshold))
    for j in range(len(news_b)):
        similar_found = False
        for i in range(len(news_a)):
            if sim[i][j] >= threshold:
                print(f"[Tansim {j}] '{news_b[j][0]}' is similar to [Tabnak {i}] '{news_a[i][0]}' --> Similarity: {sim[i][j]:.2f}")
                similar_found = True
        if not similar_found:
            unique_b.append(news_b[j])

    print("\n-- Summary --")
    print(f"Total Tabnak: {len(news_a)}, Unique: {len(unique_a)}, Duplicates: {len(news_a) - len(unique_a)}")
    print(f"Total Tansim: {len(news_b)}, Unique: {len(unique_b)}, Duplicates: {len(news_b) - len(unique_b)}")

    # Plotting the similarity distribution
    plt.figure(figsize=(8, 6))
    plt.hist(all_similarities, bins=30, edgecolor='black', color='skyblue')
    plt.title("Distribution of Cosine Similarity Scores")
    plt.xlabel("Cosine Similarity")
    plt.ylabel("Frequency")
    plt.axvline(x=threshold, color='r', linestyle='--', label=f"Threshold = {threshold}")
    plt.legend()
    plt.show()

    return unique_a, unique_b

def save_json(data, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump({"header": data}, f, ensure_ascii=False, indent=4)

# === MAIN ===

tabnak = load_json("D:/Bahonar/DataMining/Projects/news/tabnak_data.json")
tansim = load_json("D:/Bahonar/DataMining/Projects/news/tansim_data.json")

tabnak_clean = extract(tabnak)
tansim_clean = extract(tansim)

uniq_tabnak, uniq_tansim = find_unique(tabnak_clean, tansim_clean)

save_json(uniq_tabnak, "D:/Bahonar/DataMining/Projects/news/distinct_tabnak.json")
save_json(uniq_tansim, "D:/Bahonar/DataMining/Projects/news/distinct_tansim.json")

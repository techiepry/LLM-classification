import ssl
import certifi

ssl._create_default_https_context = ssl._create_unverified_context
import requests
import nltk
from nltk.sentiment import SentimentIntensityAnalyzer
from slack_sdk import WebClient
from slack_sdk.errors import SlackApiError
import csv
import time
import matplotlib.pyplot as plt



nltk.download('vader_lexicon')


NEWS_API_KEY = "8900b39b29ff4fe9953c7d8f1417349e"
SLACK_BOT_TOKEN = "xoxb-9758723487252-9758781598484-Ed99ZxWwEHRVAvRuOpgk5Jvh"
SLACK_CHANNEL = "#new-channel"  

# Initialize sentiment analyzer and Slack client
sia = SentimentIntensityAnalyzer()
slack_client = WebClient(token=SLACK_BOT_TOKEN)

def fetch_news():
    url = "https://newsapi.org/v2/everything"
    params = {
        'apiKey': NEWS_API_KEY,
        'language': 'en',
        'pageSize': 72,
        'q': 'technology',   
        'sortBy': 'publishedAt',
        'page': 1
    }
    response = requests.get(url, params=params, timeout=10) 
    data = response.json()
    if data.get('status') != 'ok':
        print("News API error:", data)
        return []
    return data.get('articles', [])


def clean_text(text):
    if not text:
        return ""
    return " ".join(text.strip().split())

def classify_sentiment(text):
    scores = sia.polarity_scores(text)
    compound = scores['compound']
    if compound >= 0.05:
        label = 'positive'
    elif compound <= -0.05:
        label = 'negative'
    else:
        label = 'neutral'
    return compound, label

def send_slack_message(text):
    try:
        slack_client.chat_postMessage(channel=SLACK_CHANNEL, text=text)
    except SlackApiError as e:
        print("Slack API error:", e.response['error'])

def save_to_csv(data, filename='news_sentiment.csv'):
    with open(filename, mode='w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['source', 'timestamp', 'cleaned_text', 'sentiment_score', 'sentiment_label'])
        writer.writeheader()
        for row in data:
            writer.writerow(row)

def main():
    print("Fetching news...")
    articles = fetch_news()
    print(f"Fetched {len(articles)} articles")

    processed = []

    for art in articles:
        title = clean_text(art.get('title', ''))
        desc = clean_text(art.get('description', ''))
        combined = f"{title} {desc}".strip()
        if not combined:
            continue

        score, label = classify_sentiment(combined)

        processed.append({
            'source': art['source']['name'],
            'timestamp': art['publishedAt'],
            'cleaned_text': combined,
            'sentiment_score': score,
            'sentiment_label': label
        })

        if label in ['positive', 'negative']:
            msg = f"*{label.upper()}* sentiment detected\nSource: {art['source']['name']}\nTitle: {title}\nScore: {score:.3f}"
            send_slack_message(msg)
            time.sleep(1)  

    save_to_csv(processed)
    print("Done! Results saved to news_sentiment.csv")
    
def plot_sentiment_distribution(data):
    # Count sentiment labels
    counts = {'positive': 0, 'negative': 0, 'neutral': 0}
    for item in data:
        label = item['sentiment_label']
        counts[label] += 1

    # Prepare data for plotting
    labels = list(counts.keys())
    values = list(counts.values())

    plt.bar(labels, values, color=['green', 'red', 'gray'])
    plt.title('Sentiment Distribution of News Articles')
    plt.xlabel('Sentiment')
    plt.ylabel('Number of Articles')
    plt.show()


if __name__ == "__main__":
    main()

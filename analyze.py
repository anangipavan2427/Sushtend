import os
import csv
from openai import OpenAI
from dotenv import load_dotenv

# Load .env variables
load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")

# Initialize OpenAI client
client = OpenAI(api_key=api_key)

def analyze_transcript(transcript):
    # Summarize
    summary_prompt = f"Summarize the following customer call in 2–3 sentences:\n\n{transcript}"
    summary = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": summary_prompt}]
    ).choices[0].message.content.strip()

    # Sentiment
    sentiment_prompt = f"Classify the customer sentiment in this call as Positive, Neutral, or Negative:\n\n{transcript}"
    sentiment = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": sentiment_prompt}]
    ).choices[0].message.content.strip()

    return summary, sentiment

def save_to_csv(transcript, summary, sentiment, filename="call_analysis.csv"):
    file_exists = os.path.isfile(filename)
    with open(filename, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        if not file_exists:
            writer.writerow(["Transcript", "Summary", "Sentiment"])
        writer.writerow([transcript, summary, sentiment])

if __name__ == "__main__":
    transcript = input("Enter customer call transcript: ")
    summary, sentiment = analyze_transcript(transcript)

    print("\n--- Analysis Result ---")
    print(f"Transcript: {transcript}")
    print(f"Summary: {summary}")
    print(f"Sentiment: {sentiment}")

    save_to_csv(transcript, summary, sentiment)
    print("\n✅ Saved to call_analysis.csv")

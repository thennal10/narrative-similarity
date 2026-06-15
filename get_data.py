import os
import json
import praw
from prawcore.exceptions import NotFound, Forbidden
from dotenv import load_dotenv
import argparse

load_dotenv()

reddit = praw.Reddit(
    client_id=os.getenv("REDDIT_CLIENT_ID"),
    client_secret=os.getenv("REDDIT_CLIENT_SECRET"),
    user_agent="Rehydration script"
)

parser = argparse.ArgumentParser(description="Rehydrate Reddit comments and group them by Writing Prompt.")    
parser.add_argument("-i", "--input", type=str, default="data/writingprompts_ids.jsonl", 
                    help="Path to the input JSONL file containing post and comment IDs.")
parser.add_argument("-o", "--output", type=str, default="stories/human_written_stories.jsonl",
                    help="Path to save the final grouped JSONL output.")
args = parser.parse_args()

def process_text(text: str, truncation: list, add_after: str) -> str:
    """Applies truncation and edge case additions to a string."""
    if text in ["[deleted]", "[removed]"]:
        return None
        
    if truncation and isinstance(truncation, list) and len(truncation) == 2:
        text = text[truncation[0]:truncation[1]]
        
    if add_after:
        text += add_after
        
    return text

grouped_data = {}
post_cache = {}  # Caches fetched post titles to avoid redundant API calls

with open(args.input, 'r', encoding='utf-8') as infile:
    for line in infile:
        if not line.strip():
            continue
            
        entry = json.loads(line)
        post_id = entry.get("post_id")
        comment_id = entry.get("comment_id")
        
        if not post_id or not comment_id:
            continue

        try:
            if post_id not in post_cache:
                # PRAW evaluates lazily; accessing .title triggers the API call
                post = reddit.submission(id=post_id)
                raw_post_text = post.title 
                
                wp_text = process_text(
                    raw_post_text, 
                    entry.get("post_truncation"), 
                    entry.get("post_add_after_truncation")
                )
                post_cache[post_id] = wp_text
            else:
                wp_text = post_cache[post_id]

            if not wp_text:
                print(f"Skipping Post {post_id}: Deleted/Removed.")
                continue

            comment = reddit.comment(id=comment_id)
            raw_comment_text = comment.body
            score = comment.score  # Grab the upvotes here
            
            story_text = process_text(
                raw_comment_text, 
                entry.get("comment_truncation"), 
                entry.get("comment_add_after_truncation")
            )

            if not story_text:
                print(f"Comment {comment_id} has been deleted/removed.")
                story_text = None
            
            if wp_text not in grouped_data:
                grouped_data[wp_text] = {
                    "wp": wp_text,
                    "stories": [],
                    "upvotes": []
                }
            
            grouped_data[wp_text]["stories"].append(story_text)
            grouped_data[wp_text]["upvotes"].append(score)

        except NotFound:
            print(f"Skipping {post_id}/{comment_id}: Not found (404).")
        except Forbidden:
            # Triggers if a subreddit was made private after the data was scraped
            print(f"Skipping {post_id}/{comment_id}: Access forbidden (403).") 
        except Exception as e:
            print(f"Error fetching {post_id}/{comment_id}: {e}")

with open(args.output, 'w', encoding='utf-8') as outfile:
    # Write the required configuration header first
    config_row = {
        "model_name": None, 
        "config": {}, 
        "use_wp": True, 
        "word_range": [200, 300], 
        "max_score": 100, 
        "max_n": 2, 
        "window": 900, 
        "seed": 0
    }
    outfile.write(json.dumps(config_row, ensure_ascii=False) + '\n')
    
    # Write each grouped writing prompt as a new JSON line
    for wp_data in grouped_data.values():
        outfile.write(json.dumps(wp_data, ensure_ascii=False) + '\n')

print("Data collection and formatting complete.")


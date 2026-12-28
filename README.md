# LangChain Desearch Integration

Use the Desearch Search API in LangChain to find ranked web pages and the passages that match your query.

## Features

- **Grouped Tools**:
  - **Search Tools**: Search the web with the Search API, find X posts or extract a page.
  - **Twitter Tools**: Tools specifically for Twitter-related operations, including trends and searching one user's posts.
  - **Social Tools**: Public TikTok, Facebook, Instagram, YouTube, Reddit and Threads data, one tool per platform, with cursor paging.
  - **People Tools**: Find people on X, LinkedIn, YouTube and TikTok who match a plain-language description, and browse everyone your searches found.
  - **Company Tools**: Find companies that match a plain-language description, or enrich the domains you have, with public emails, phones, social profiles and leaders.

## Installation

These examples use the source in this repository. From the repository root, install it in a fresh Python 3.10 or newer environment.

```bash
pip install .
```

Set `DESEARCH_API_KEY` in your environment using a key from the [Desearch Console](https://console.desearch.ai/?utm_source=langchain-desearch&utm_medium=referral&utm_campaign=readme). Keep the key out of your code.

## Search the web

`SearchApiTool` calls the Search API (`POST /search`). Each result includes a URL and title. Use `highlights` to see the matching passages.

```python
from langchain_desearch import SearchApiTool

search = SearchApiTool()
response = search.invoke({"query": "How do ocean tides work?", "highlights": True})
if isinstance(response, str):
    raise RuntimeError("Search request failed")
for page in response["results"]:
    print(page["title"], page["url"], page.get("highlights"))
```

## Usage

### Tools

Every tool is importable from `langchain_desearch.tools`, reads `DESEARCH_API_KEY` from the environment, and works with `invoke` and `ainvoke`. The tools added in 1.2.0 and 1.3.0 are also exported from `langchain_desearch`.

| Tool class | Tool name | What it returns | desearch-py method | Group |
| --- | --- | --- | --- | --- |
| `SearchApiTool` | `search_api_tool` | Ranked pages, each with the passage that best matches the query (`POST /search`) | `search_api` | `search_tools` |
| `BasicWebSearchTool` | `basic_web_search_tool` | Web search results (title, link, snippet) | `web_search` | `search_tools` |
| `BasicTwitterSearchTool` | `basic_twitter_search_tool` | X posts matching a query and filters | `x_search` | `search_tools`, `twitter_tools` |
| `WebExtractTool` | `web_extract_tool` | A page's text or HTML (`GET /web/extract`) | `extract` | `search_tools` |
| `FetchTweetsByUrlsTool` | `fetch_tweets_by_urls_tool` | Posts by URL | `x_posts_by_urls` | `twitter_tools` |
| `FetchTweetsByIdTool` | `fetch_tweets_by_id_tool` | One post by ID | `x_post_by_id` | `twitter_tools` |
| `FetchLatestTweetsTool` | `fetch_latest_tweets_tool` | A user's latest posts | `x_user_posts` | `twitter_tools` |
| `FetchTweetsAndRepliesByUserTool` | `fetch_tweets_and_replies_by_user_tool` | A user's posts and replies | `x_user_replies` | `twitter_tools` |
| `FetchRepliesByPostTool` | `fetch_replies_by_post_tool` | Replies to a post | `x_post_replies` | `twitter_tools` |
| `FetchRetweetsByPostTool` | `fetch_retweets_by_post_tool` | Users who reposted a post | `x_post_retweeters` | `twitter_tools` |
| `FetchTwitterUserTool` | `fetch_twitter_user_tool` | A user's profile and timeline | `x_user_posts` | `twitter_tools` |
| `SearchTweetsByUserTool` | `search_tweets_by_user_tool` | One user's posts matching a query (`GET /twitter/post/user`) | `x_posts_by_user` | `twitter_tools` |
| `FetchTwitterTrendsTool` | `fetch_twitter_trends_tool` | Trending topics for a WOEID | `x_trends` | `twitter_tools` |
| `TikTokTool` | `tiktok_tool` | TikTok posts, profiles, comments, hashtags, trending | `tiktok_*` (7 actions) | `social_tools` |
| `FacebookTool` | `facebook_tool` | Facebook posts, profiles, comments; Ad Library search | `facebook_*` (6 actions) | `social_tools` |
| `InstagramTool` | `instagram_tool` | Instagram posts, profiles, comments, hashtags; profile search | `instagram_*` (6 actions) | `social_tools` |
| `YouTubeTool` | `youtube_tool` | YouTube search, videos, transcripts, comments, channels and their uploads | `youtube_*` (6 actions) | `social_tools` |
| `RedditTool` | `reddit_tool` | Reddit search, subreddits and their posts, posts, comment trees | `reddit_*` (5 actions) | `social_tools` |
| `ThreadsTool` | `threads_tool` | Threads post and account search, profiles, latest posts, a post with replies | `threads_*` (5 actions) | `social_tools` |
| `PeopleSearchTool` | `people_search_tool` | People matching a description (billed, 1-5 minutes) | HTTP `/desearch/people` | `people_tools` |
| `PeopleProfilesTool` | `people_profiles_tool` | People earlier searches found (free) | HTTP `/desearch/people` | `people_tools` |

All tools set `return_direct=True`, so an agent returns their output as its answer. Create a tool with `return_direct=False` (for example `TikTokTool(return_direct=False)`) if the agent should read the result and keep going.

### Grouped Tools

The groups are lists in `langchain_desearch.search_tools`.

#### Search Tools
By default, `create_search_agent` binds `search_tools` and directs general web searches to `search_api_tool`.

- `SearchApiTool` returns ranked pages. Use `mode` (`fast` or `balanced`), `count`, `start_date`, `end_date`, `highlights` and `page_text` to control the results.
- `BasicWebSearchTool` returns links and snippets.
- `BasicTwitterSearchTool` finds X posts with filters.
- `WebExtractTool` reads a public page as text or HTML.

#### Legacy AI Search for existing customers

`DesearchTool` (summary), `AIWebLinksSearchTool` (web links) and `AIXLinksSearchTool` (X posts) remain available from `langchain_desearch`. They are excluded from `search_tools` and `twitter_tools`. Existing customers can pass an explicit list with `tools=` to `create_search_agent`. The `legacy_search_tools` list in `langchain_desearch.search_tools` contains all three.

#### Twitter Tools
The `twitter_tools` group contains tools specifically for Twitter-related operations:
- `BasicTwitterSearchTool`: Perform a basic Twitter search using Desearch.
- `FetchTweetsByUrlsTool`: Retrieve tweets from specific URLs.
- `FetchTweetsByIdTool`: Fetch tweets using their unique IDs.
- `FetchLatestTweetsTool`: Get the latest tweets from a specific user.
- `FetchTweetsAndRepliesByUserTool`: Retrieve tweets and replies from a user.
- `FetchRepliesByPostTool`: Fetch replies to a specific Twitter post.
- `FetchRetweetsByPostTool`: Retrieve users who retweeted a specific post.
- `FetchTwitterUserTool`: Get detailed information about a Twitter user.
- `SearchTweetsByUserTool`: Search one user's posts, optionally matching a query.
- `FetchTwitterTrendsTool`: Get trending topics for a location by WOEID (Worldwide is 1, the default; the United States is 23424977).

#### Social Tools
The `social_tools` group has one tool per platform: `TikTokTool` (`tiktok_tool`), `FacebookTool` (`facebook_tool`), `InstagramTool` (`instagram_tool`), `YouTubeTool` (`youtube_tool`), `RedditTool` (`reddit_tool`) and `ThreadsTool` (`threads_tool`). Each takes an `action` and the fields that action needs, so an agent gets six tools instead of thirty-five.

| Tool | `action` | Required | Optional | desearch-py method | Pages |
| --- | --- | --- | --- | --- | --- |
| `tiktok_tool` | `search` | `query` | `count`, `cursor`, `sort` | `tiktok_search` | yes |
| | `post` | `id` (video ID) | | `tiktok_post_by_id` | |
| | `profile` | `username` | | `tiktok_profile` | |
| | `profile_posts` | `username` | `count`, `cursor` | `tiktok_profile_posts` | yes |
| | `comments` | `video_id` (a post's `id`) | `count`, `cursor` | `tiktok_comments` | yes |
| | `hashtag` | `tag` | `count`, `cursor` | `tiktok_hashtag` | yes |
| | `trending` | | `region` (default `US`), `count` | `tiktok_trending` | no |
| `facebook_tool` | `search` | `query` | `count`, `cursor` | `facebook_search` (Meta Ad Library) | yes |
| | `post` | `id` | | `facebook_post_by_id` | |
| | `profile` | `profile_id` (ID, username or handle) | | `facebook_profile` | |
| | `profile_posts` | `profile_id` | `count`, `cursor` | `facebook_profile_posts` | yes |
| | `comments` | `post_id` | `count`, `cursor` | `facebook_comments` | yes |
| | `hashtag` | `tag` | `count`, `cursor` | `facebook_hashtag` (Meta Ad Library) | yes |
| `instagram_tool` | `search` | `query` | `count` | `instagram_search` (profiles) | no |
| | `post` | `id` (shortcode, media ID or post URL) | | `instagram_media` | |
| | `profile` | `username` | | `instagram_profile` | |
| | `profile_posts` | `username` | `count`, `cursor` | `instagram_profile_posts` | yes |
| | `comments` | `shortcode` (the code in `instagram.com/p/<shortcode>/`) | `count`, `cursor` | `instagram_comments` | yes |
| | `hashtag` | `tag` | `count`, `cursor` | `instagram_hashtag` | yes |
| `youtube_tool` | `search` | `query` | `type`, `upload_date`, `sort_by`, `duration`, `cursor` | `youtube_search` | yes |
| | `video` | `id` (video ID or URL) | | `youtube_video` | |
| | `transcript` | `video_id` | `language` | `youtube_transcript` | |
| | `comments` | `video_id` | `order`, `cursor` | `youtube_comments` | yes |
| | `channel` | `handle` (with or without `@`, or `UC…` ID) | | `youtube_channel` | |
| | `channel_videos` | `handle` | `sort`, `cursor` | `youtube_channel_videos` | yes |
| `reddit_tool` | `search` | `query` | `sort`, `timeframe`, `cursor` | `reddit_search` | yes |
| | `subreddit` | `name` (case-sensitive) | | `reddit_subreddit` | |
| | `subreddit_posts` | `name` | `sort`, `timeframe`, `cursor` | `reddit_subreddit_posts` | yes |
| | `post` | `id` (post ID or URL) | | `reddit_post_by_id` | |
| | `comments` | `post_id` | `cursor` | `reddit_comments` | yes |
| `threads_tool` | `search` | `query` | `start_date`, `end_date` | `threads_search` | no |
| | `search_users` | `query` | | `threads_search_users` | no |
| | `profile` | `username` | | `threads_profile` | |
| | `profile_posts` | `username` | | `threads_profile_posts` | no |
| | `post` | `id` (URL or shortcode) | | `threads_post_by_id` | |

- `post`, `profile`, `video`, `transcript`, `channel` and `subreddit` return one object. The other actions return `{"results": [...], "next_cursor": ...}`.
- `count` is a maximum (1-100). The API default is 10 for `search` and 20 elsewhere. A page can hold fewer items without being the last one. YouTube, Reddit and Threads take no `count`: a page is whatever the platform returns.
- To read the next page, call the tool again with the same action and target and `cursor` set to `next_cursor`. `next_cursor` is `None` on the last page, and on `tiktok_tool` `trending`, `instagram_tool` `search` and every `threads_tool` action, which do not paginate. A cursor is opaque and is sent back unchanged; it is valid for 24 hours.
- A missing target, a field the action does not use, or a `cursor` on an action that does not page raises a validation error that names the fields the action takes, before any request is sent. Empty strings count as unset.
- A leading `@` is removed from `username` and `profile_id`, a leading `#` from `tag`, and a leading `r/` from a subreddit `name`. A YouTube `handle` is sent as is.
- Fields with a fixed set of values (`type`, `upload_date`, `sort_by`, `duration`, `order`, `sort`, `timeframe`) are checked per action before any request, and `start_date`/`end_date` must be `YYYY-MM-DD`.
- `youtube_tool` `transcript` returns a not-found error (not charged) when the video has no captions. Each YouTube, Reddit and Threads call is billed as one request, including an empty page.
- `facebook_tool` `search` and `hashtag` read the public Meta Ad Library, not organic posts.

#### People Tools
The `people_tools` group contains the [People Search](https://www.desearch.ai/docs/guide/apis/people-search?utm_source=langchain-desearch&utm_medium=referral&utm_campaign=readme) tools:
- `PeopleSearchTool` (`people_search_tool`): Start a People Search on `x`, `linkedin`, `youtube` or `tiktok` and wait for it. Returns compact people: name, handle, url, platform, audience, location, fit score, why they matched, contacts and links.
- `PeopleProfilesTool` (`people_profiles_tool`): List the people your earlier searches found on one platform, with filters (`has=["email"]`, audience range, minimum score, location, verified) and sorting. Free.

> **Billing and timing**: `people_search_tool` is billed. Starting a search reserves `count` profiles (5-200) at the route price; you pay only for the profiles it delivers, and a search that finds no one is free. A search runs in the background for 1-5 minutes. The tool waits up to `timeout` seconds (default 300), then returns the people found so far with the `task_id`. Call it again with only `task_id` to keep waiting: that is free and does not start a new search. `people_tools` is kept out of `search_tools`, so the default agent cannot start a People Search.

#### Company Tools
The `company_tools` group contains the [Company Search](https://www.desearch.ai/docs/guide/apis/company-search?utm_source=langchain-desearch&utm_medium=referral&utm_campaign=readme) tools:
- `CompanySearchTool` (`company_search_tool`): Start a Company Search from a plain-language description and wait for it. Returns compact companies: domain, name, url, location, fit score and why it matched, primary email and contact, public emails, phones and social profiles (each with the page it came from), and leaders with their LinkedIn profiles and emails.
- `CompanyEnrichTool` (`company_enrich_tool`): Start a Company Enrich for 1-200 domains you already have and wait for it. Same company fields, one company per domain, with no fit score (`score` is `None`).
- `CompanyTasksTool` (`company_tasks_tool`): List your Company Search and Company Enrich tasks, newest first, filtered by `type` (`search` or `enrich`), `status` and `metadata`. Free.
- `CompanyTaskControlTool` (`company_task_control_tool`): Pause, resume or cancel a company task (`action`). Free.

> **Billing and timing**: `company_search_tool` and `company_enrich_tool` are billed. Company Search reserves `count` companies (5-200) and Company Enrich one company per domain, at the route's per-company price ([prices](https://desearch.ai/pricing?utm_source=langchain-desearch&utm_medium=referral&utm_campaign=readme)); you pay only for the companies a task delivers (at least 1 when it delivers any, for Company Search and Company Enrich alike), and a task that delivers none is free. A task runs in the background for minutes. The tools wait up to `timeout` seconds (default 300), then return the companies delivered so far with the `task_id`. Call either tool again with only `task_id` to keep waiting: that is free and does not start a new task. `company_tools` is kept out of `search_tools`, so the default agent cannot start a company task.

### Examples

#### Retrieve sources for a RAG prompt

This LangChain pipeline turns Search API results into a prompt for your chat model. It keeps each passage next to its source URL.

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_desearch import SearchApiTool

def retrieve(question):
    response = SearchApiTool().invoke({"query": question, "highlights": True})
    if isinstance(response, str):
        raise RuntimeError("Search request failed")
    return "\n".join(
        f"{page['url']} {' '.join(page.get('highlights') or [])}"
        for page in response["results"]
    )

prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer from the supplied passages and cite their URLs."),
    ("human", "{question}\n\nSources:\n{sources}"),
])
chain = {"question": RunnablePassthrough(), "sources": RunnableLambda(retrieve)} | prompt
print(chain.invoke("What causes a spring tide?").to_messages())
```

To generate an answer, append your chat model to the pipeline with `chain | llm` and invoke the resulting chain with a question.

#### Use the Search API with an agent

Pass your tool-calling chat model and a question to `search_web`. The agent returns the tool output directly.

```python
from langchain_desearch.agent import create_search_agent

def search_web(llm, question):
    agent = create_search_agent(llm)
    result = agent.invoke({"input_message": f"Use search_api_tool to research {question}"})
    return result["output"]
```

#### Read a page and search X

```python
from langchain_desearch import BasicTwitterSearchTool, WebExtractTool

text = WebExtractTool().invoke({"url": "https://oceanservice.noaa.gov/facts/tides.html"})
posts = BasicTwitterSearchTool().invoke({"query": "spring tides", "sort": "Top"})
```

#### Using the Social Tools
```python
from langchain_desearch import FacebookTool, InstagramTool, TikTokTool
from dotenv import load_dotenv
load_dotenv()

tiktok = TikTokTool()
profile = tiktok.invoke({"action": "profile", "username": "tiktok"})
print(profile["nickname"], profile["followers"])

# Read up to three pages of a hashtag, following next_cursor.
cursor = None
for _ in range(3):
    page = tiktok.invoke({"action": "hashtag", "tag": "ai", "count": 20, "cursor": cursor})
    for post in page["results"]:
        print(post["id"], post.get("text"))
    cursor = page["next_cursor"]
    if cursor is None:  # last page
        break

# A post's id is the video_id for its comments.
video_id = page["results"][0]["id"]
comments = tiktok.invoke({"action": "comments", "video_id": video_id, "count": 10})

# Instagram comments take the post shortcode.
instagram = InstagramTool()
posts = instagram.invoke({"action": "profile_posts", "username": "instagram", "count": 12})
shortcode = posts["results"][0]["shortcode"]
comments = instagram.invoke({"action": "comments", "shortcode": shortcode})

# Facebook search reads the Meta Ad Library.
ads = FacebookTool().invoke({"action": "search", "query": "running shoes", "count": 10})
print(len(ads["results"]), ads["next_cursor"])
```

#### Using the YouTube, Reddit and Threads Tools
```python
from langchain_desearch import RedditTool, ThreadsTool, YouTubeTool

youtube = YouTubeTool()
videos = youtube.invoke({"action": "search", "query": "bittensor", "type": "videos"})
video_id = videos["results"][0]["id"]
transcript = youtube.invoke({"action": "transcript", "video_id": video_id, "language": "en"})
print(transcript["text"][:200])

# Page through a channel's uploads.
page = youtube.invoke({"action": "channel_videos", "handle": "@MrBeast", "sort": "popular"})
if page["next_cursor"]:
    page = youtube.invoke({
        "action": "channel_videos", "handle": "@MrBeast", "sort": "popular",
        "cursor": page["next_cursor"],
    })

reddit = RedditTool()
top = reddit.invoke({"action": "subreddit_posts", "name": "AskReddit", "sort": "top", "timeframe": "week"})
post_id = top["results"][0]["id"]
tree = reddit.invoke({"action": "comments", "post_id": post_id})
for comment in tree["results"]:
    print(comment["author"], len(comment["replies"]))

# Threads returns one page; a post comes with its replies.
post = ThreadsTool().invoke({"action": "post", "id": "https://www.threads.com/@zuck/post/DK-BydcJHkF"})
print(post["text"], len(post["comments"]))
```

To give an agent the social tools, pass `social_tools` from `langchain_desearch.search_tools`.

#### Using People Search
```python
from langchain_desearch.tools import PeopleSearchTool, PeopleProfilesTool
from dotenv import load_dotenv
load_dotenv()

# Start a billed search and wait up to 5 minutes for it.
people = PeopleSearchTool().invoke({
    "query": "Indie hackers building in public who share their MRR",
    "platform": "x",
    "count": 25,
    "min_score": 60,
    "min_followers": 1000,
    "timeout": 300,
})
print(people["status"], len(people["people"]))
for person in people["people"]:
    print(person["handle"], person.get("audience"), person.get("why"))

# Still running? Keep waiting on the same search (free, nothing new is billed).
if not people["done"]:
    people = PeopleSearchTool().invoke({"task_id": people["task_id"], "timeout": 300})

# Browse everyone your X searches found who has a public email (free).
library = PeopleProfilesTool().invoke({
    "platform": "x",
    "has": ["email"],
    "min_audience": 1000,
    "sort": "score",
    "limit": 25,
})
print(library["total"], library.get("next_cursor"))
```

Platform filters for `people_search_tool`:

| Platform | Filters |
| --- | --- |
| `x` | `min_followers`, `max_followers`, `verified_only`, `countries`, `keywords`, `exclude_keywords` |
| `linkedin` | `min_followers`, `max_followers`, `countries`, `keywords`, `exclude_keywords` |
| `youtube` | `min_subscribers`, `max_subscribers`, `countries`, `require_contact`, `keywords`, `exclude_keywords` |
| `tiktok` | `min_followers`, `max_followers`, `require_contact`, `keywords`, `exclude_keywords` |

A filter that does not apply to the platform is rejected before any request is sent, so nothing is billed. Every search also takes `count`, `min_score`, `exclude` (handles to leave out) and `idempotency_key` (sending the same key again returns the first search instead of billing a new one).

To give an agent the People tools, pass `people_tools` from `langchain_desearch.search_tools` to your agent. Like the other tools, they set `return_direct=True`; create them with `PeopleSearchTool(return_direct=False)` if the agent should read the result and keep going.

#### Using Company Search
```python
from langchain_desearch.tools import (
    CompanyEnrichTool,
    CompanySearchTool,
    CompanyTasksTool,
)
from dotenv import load_dotenv
load_dotenv()

# Start a billed Company Search and wait up to 5 minutes for it.
companies = CompanySearchTool().invoke({
    "query": "Series A fintech startups in Berlin building payment infrastructure",
    "count": 25,
    "countries": ["DE"],
    "require": ["email"],
    "metadata": {"campaign": "q4-outbound"},
    "idempotency_key": "q4-berlin-fintech",
    "timeout": 300,
})
print(companies["status"], len(companies["companies"]))
for company in companies["companies"]:
    print(company["domain"], company.get("score"), company.get("primary_email"))

# Still running? Keep waiting on the same task (free, nothing new is billed).
if not companies["done"]:
    companies = CompanySearchTool().invoke({"task_id": companies["task_id"], "timeout": 300})

# Contacts and leaders for domains you already have (billed, one company per domain).
enriched = CompanyEnrichTool().invoke({"domains": ["acme.com", "https://www.beta.io/about"]})

# Your company tasks for one campaign (free).
tasks = CompanyTasksTool().invoke({"metadata": {"campaign": "q4-outbound"}})
```

`company_search_tool` also takes `min_score`, `exclude` (domains or URLs to leave out, up to 1000), `countries` (ISO codes or names, up to 20), `require` (`email`, `phone`, `linkedin`, `leader`, `leader_email`: a company without all of them is not delivered or billed), and `max_cost_usd` and `continue_from` (see below). Both start tools take `roles` (`ceo`, `founder`, `cto`, `cfo`, `coo`, `cmo`, `president`, `owner`, `managing_director`; default `ceo`, `founder`, `cto`, `cfo`), `infer_emails` and `verify_emails` (both default true), `metadata` (your own labels) and `idempotency_key`. Values the API would reject are refused before any request is sent, so nothing is billed.

Each company has `enrichment` with a `status` (`partial` while any stage, such as leaders, inferred emails or email checks, is still `pending`, then `complete`) and each stage. A stage cut by the task's time limit is `skipped`, with an `enrichment.errors` entry and the task's `enrichment_time_limit` warning. The tools read every company again on each call, so they return the latest version. A finished task has `completion_reason`, `coverage_limited` (when a budget stopped it before `count`) and `warnings`, such as `planning_fallback`, `ai_scoring_unavailable`, `enrichment_time_limit` or `linkedin_verification_unavailable`. A People Search `task_id` does not work on the company tools, and a company `task_id` does not work on `people_search_tool`.

**Search budget and continuing a search** (1.4.0, needs the Company Search API release of desearch-public-api#624). Without a budget, a search stops once it costs more than the companies it found pay for: `coverage_limited` is true and `completion_reason` is `cost_limit`, with fewer than `count` companies. Its `next_step` then offers a new search with `continue_from`:

- `continue_from`: the `task_id` of an ended Company Search. The new search leaves out every company that one delivered or held for review, so it only finds new ones. Send the same query and filters with the `count` still wanted. It cannot be combined with `task_id`, which waits on a search instead.
- `max_cost_usd`: a search budget in USD (above 0, at most 100, at least what `count` reserves; the API refuses a lower one with the minimum and charges nothing). The whole budget is reserved, the search keeps going until it delivers `count` or spends the budget, and its search effort is billed up to the budget even when it finds few companies or none. The unused part is returned. The tool tells the agent to set it only when the user agreed to that budget.

```python
more = CompanySearchTool().invoke({
    "query": "Series A fintech startups in Berlin building payment infrastructure",
    "count": 25,
    "countries": ["DE"],
    "require": ["email"],
    "continue_from": companies["task_id"],
    "max_cost_usd": 5,  # only with the user's OK: billed up to $5 even if few companies are found
})
```

A query can restrict the search to companies it names with their websites ("Restrict this search to Acme (acme.com.au) and Beta (beta.co.uk). Return only those."): only those domains are checked, and the task ends with `completion_reason` `all_domains_processed`. Companies named without their websites do not restrict it, and the task has the warning `scope_not_applied`.

To give an agent the Company tools, pass `company_tools` from `langchain_desearch.search_tools` to your agent. Like the other tools, they set `return_direct=True`; create them with `CompanySearchTool(return_direct=False)` if the agent should read the result and keep going.

### Running tests

Run the unit suite from the repository root. It checks agent defaults and explicit legacy calls without a live key.

```bash
pytest tests/unit_tests
```

To check a live Search API call, run the [web search example](#search-the-web) with your environment key. The following checks make additional billable requests.

- The [integration tests](tests/integration_tests) and [full coverage script](scripts/e2e-full-coverage.py) include legacy calls for existing customers. The script starts a People Search only with `--with-people`.
- The [social smoke script](scripts/e2e-youtube-reddit-threads.py) exercises YouTube, Reddit and Threads. Use `--base-url` and `--key-env` to select the deployment and key variable.

## Project Structure

```
langchain_desearch/
├── langchain_desearch/
│   ├── __init__.py
│   ├── tools.py
│   ├── people.py
│   ├── social.py
│   ├── companies.py
│   ├── search_tools.py
│   ├── agent.py
├── examples/
│   ├── tools.py
│   ├── RAG.py
│   ├── agent.py
├── scripts/
│   ├── e2e-full-coverage.py
├── tests/
│   ├── test_tools.py
│   ├── test_tools_real.py
├── .env
├── README.md
├── setup.py
├── requirements.txt
```

## Contributing

1. Fork the repository.
2. Create a new branch for your feature or bug fix:
   ```bash
   git checkout -b feature-name
   ```
3. Commit your changes:
   ```bash
   git commit -m "Add feature-name"
   ```
4. Push to your branch:
   ```bash
   git push origin feature-name
   ```
5. Create a pull request.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.

## Contact

For questions or support, please contact [your-email@example.com].
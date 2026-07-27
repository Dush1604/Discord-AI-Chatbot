# Discord AI Movie Recommender

A Discord bot that recommends movies to users through two complementary approaches: a collaborative-filtering model trained on the MovieLens 100k dataset, and OpenAI's API for natural-language synopses and AI-generated recommendations based on a user's rating history.

## How it works

Users register with the bot, rate movies they've seen, and can then get recommendations two ways:

- **Collaborative filtering (`!rec`)** — uses SVD (via the [`surprise`](http://surpriselib.com/) library) trained on the [MovieLens 100k](https://grouplens.org/datasets/movielens/100k/) dataset plus each user's own ratings, and predicts how much they'd like a specific movie.
- **AI-powered (`!airec`, `!synopsis`)** — sends a user's rating history to OpenAI's API and asks it to recommend movies the user hasn't rated yet, or generate a short synopsis for any title.

Each Discord user is mapped to a synthetic "user ID" in the MovieLens dataset (existing MovieLens users are reused as a cold-start base for the collaborative filtering model), and new ratings are appended directly to the dataset so the model improves as people use the bot.

## Commands

| Command | Description |
|---|---|
| `!add_user` | Registers your Discord account with the bot |
| `!search <title>` | Finds movie IDs matching a title (needed before rating) |
| `!rate <movie_id> <rating>` | Rates a movie from 1–5 |
| `!summary` | Shows all movies you've rated |
| `!rec <movie_id>` | Predicts your rating for a specific movie using the SVD model |
| `!airec` | Uses OpenAI to recommend 5 movies based on your rating history |
| `!synopsis <title>` | Uses OpenAI to generate a short synopsis for a movie |

## Setup

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Set up credentials.** Copy `.env.example` to `.env` and fill in your own values:
   ```bash
   cp .env.example .env
   ```
   - `TOKEN` — a [Discord bot token](https://discord.com/developers/applications)
   - `OPEN_AI_KEY` — an [OpenAI API key](https://platform.openai.com/api-keys)

3. **Run the bot**
   ```bash
   python bot/recbot.py
   ```

4. Invite the bot to your server with the `message_content` intent enabled, then run `!add_user` in a channel it can see to get started.

## Repository structure

```
bot/
├── recbot.py       # Bot logic, commands, and OpenAI integration
└── ml-100k/        # MovieLens 100k dataset (ratings, users, movie metadata)
requirements.txt
.env.example
```

## Tech stack

Python · discord.py · OpenAI API · pandas · scikit-surprise (SVD)

## License

MIT — see [LICENSE](LICENSE).

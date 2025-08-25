import discord
from openai import OpenAI
import os
import pandas as pd
from dotenv import load_dotenv
from discord.ext import commands
from surprise import Dataset, Reader, SVD
import math

load_dotenv()
GUILD = 'Input_Your_Server_Name_Here'
intents = discord.Intents.default()
intents.message_content = True

client = OpenAI(api_key=os.getenv("OPEN_AI_KEY"))
system_prompt = {"role": "system", "content": "you are a helpful assistant"}
# messages = [{"role": "system", "content": system_prompt}]
user_messages = {}

# command prefix is added to the start of each command name to create the command
# this bot will listen for !add_user !search !rate and !rec
bot = commands.Bot(command_prefix='!', intents=intents)

# dictionary maps the discord user id to their movielens user_id (in the u.user file)
user_id_mapping= {}
# dictionary maps the discord username to their movielens user_id
username_mapping = {}

# dictionary maps the movie title to the movielens movie_id (in the u.item file)
movie_titles = {}

# next movielens user_id we should assign to a discord user
# after assigning this id, we need to increment it
# that way each new discord user will have a unique movielens user_id
next_user_id = 0

# filepaths to the user, item, and data files
user_filepath = './ml-100k/u.user'
data_filepath = './ml-100k/u.data'
movie_filepath = './ml-100k/u.item'


# called when the bot is started
# load in all registered discord users
def load_users():
    global next_user_id
    # the last two columns in the table are being co-opted to store the username and discord id
    # they normally contain the occupation and zip code, but we don't use this information in our model
    user_data = pd.read_csv(user_filepath, delimiter="|", names=['user_id', 'age', 'gender', 'discord_username', 'discord_user_id'])

    # for each row in the dataset
    for _, row in user_data.iterrows():
        # discord users in the dataset have their gender marked as D
        if row['gender'] != 'D':
            continue
        # add the user to the dictionaries
        user_id_mapping[str(row['discord_user_id'])] = row['user_id']
        username_mapping[row['discord_username']] = row['user_id']
    # find the largest user_id that already exists in the table and add 1
    # this will be assigned to the next discord user we register
    next_user_id = max(user_data['user_id'].tolist(), default=0) + 1


# called when the bot is started
# creates a dictionary that maps the movie title the movie_id for every movie in the table
def load_movies(file='./ml-100k/u.item'):
    # movie file is not utf-8 encoded, we have to provide the correct encoding to avoid an error
    item_data = pd.read_csv(file, delimiter='|', encoding='ISO-8859-1', usecols=[0, 1], names=['movie_id', 'title'])
    for _, row in item_data.iterrows():
        movie_titles[row['title']] = row['movie_id']


# initialize our dictionaries
load_users()
load_movies()


# decorators change the functionality of functions
# this one marks it as a handler for the ready event
# this function will trigger exactly once, when the bot starts up
@bot.event
async def on_ready():
    print(f'{bot.user} is now running!')


# this decorator marks the function as a handler for the !add_user command
# we can name the function anything we want, but we use add_user to be consistent
@bot.command(name='add_user')
async def add_user(ctx):
    """
    Adds user to implement an account functionality.

    :param ctx:
    :return:
    """
    # we modify next_user_id in this function, it has to be declared global or else we end up shadowing it instead
    global next_user_id
    discord_user_id = str(ctx.author.id)
    discord_username = ctx.author.name
    # first check to see if the user is already registered
    if discord_username in username_mapping:
        # we don't have to do anything, notify the user
        await ctx.send(f"{discord_username} is already registered with movielens id {username_mapping[discord_username]}")
        return
    # notice that we do not use an else block but instead return early
    # this makes our code much easier to read!

    # since we got here, user is not already registered: we register them
    username_mapping[discord_username] = next_user_id
    user_id_mapping[discord_user_id] = next_user_id
    # we have to update the next_user_id
    next_user_id += 1
    # how do we remember users we have added after turning the program off?
    # add the row to the file!
    new_user_data = f"{next_user_id}|18|D|{discord_username}|{discord_user_id}\n"
    # 'a' means that we open the file in append mode, we just write new stuff at the end of the file
    # write does not automatically add new lines, we have to make sure we add a trailing new line so that the structure
    # of the file is maintained. When in doubt: just run the code and check on the file yourself
    with open('./ml-100k/u.user', 'a') as f:
        f.write(new_user_data)

    # notify the user that they have been registered
    await ctx.send(f"Hi {discord_username}, you have id {discord_user_id}, internal id {next_user_id}")

# since users don't know what movie id goes with which movie, we need a function that will give them that information
# this command takes a portion of a movie title and finds all movies in the list containing the title fragment
# the code lists the movie_id then the full title

# since title_search appears after * in the parameter list, that means that all words after !search are included in the variable
# any variable before * will only hold one word at a time


@bot.command(name='search')
async def search(ctx, *, title_search: str): # All words after !search will be put into tile_search
    """
    Searches for movie titles in the file with the collection of movies.

    :param ctx:
    :param title_search:
    :return:
    """
    # place to keep matches
    matches = []
    # iterate over the keys and values of movie_titles
    for title, id in movie_titles.items():
        # check if title search is contained in the title
        if title_search.lower() in title.lower():
            # it is, add it to the list
            matches.append((title, id))
    result = ""
    # exit early if no matches were found
    # this is more likely than not because the database is very limited
    if len(matches) == 0:
        await ctx.send("Could not find any movies that match your search!")
        return

    # limit results in case they search for "the"
    if len(matches) > 10:
        matches = matches[0:10]

    # format the results in a nice string
    message = ""
    for item in matches:
        message += f"{item[1]}: {item[0]}\n"

    # post the results for the user to see
    await ctx.send(message)


# add the users rating for the movie to the u.data table
# expected format: !rate movie_id rating
# if the user mixes up the movie_id and the rating then they are going to get bad recommendations
# this is why we want to use a more robust interface!
@bot.command(name='rate')
async def rate(ctx, movie_id: int, rating: int):
    """
    Allows the use to add a rating to a specific movie using the movie's ID.

    :param ctx:
    :param movie_id:
    :param rating:
    :return:
    """
    # Check if user is registered
    if ctx.author.name not in username_mapping:
        await ctx.send("Use !add_user to register yourself before rating movies.")
        return

    # Snap ratings to within [1, 5]
    if rating < 1:
        rating = 1
    if rating > 5:
        rating = 5

    user_id = username_mapping[ctx.author.name]

    # Load the u.data file into a pandas DataFrame
    column_names = ['user_id', 'movie_id', 'rating', 'timestamp']
    data = pd.read_csv(data_filepath, delimiter='\t', names=column_names)

    # Check if the user has already rated the movie
    existing_rating = data[(data['user_id'] == user_id) & (data['movie_id'] == movie_id)]

    if not existing_rating.empty:
        # Update the existing rating
        data.loc[(data['user_id'] == user_id) & (data['movie_id'] == movie_id), 'rating'] = math.floor(rating)
        await ctx.send(f"Updated your rating for movie ID {movie_id} to {math.floor(rating)}.")
    else:
        # Add a new rating if one does not exist
        new_entry = {'user_id': user_id, 'movie_id': movie_id, 'rating': rating, 'timestamp': 0}
        data = pd.concat([data, pd.DataFrame([new_entry])], ignore_index=True)
        await ctx.send(f"Added a new rating for movie ID {movie_id}: {rating}.")

    # Save the updated DataFrame back to the file
    data.to_csv(data_filepath, sep='\t', index=False, header=False)


# we want a command to predict a rating for a movie
# expected format: !rec movie_id
# user needs to use !search to figure out the movie id from the title
@bot.command(name='rec')
async def rec(ctx: commands.Context, movie_id: int):
    """
    Recommends a movie given a specific movie ID.

    :param ctx:
    :param movie_id:
    :return:
    """
    # Get the user id
    if ctx.author.name not in username_mapping:
        await ctx.send("Register user !add_user before rating titles.")
        return

    user_id = username_mapping[ctx.author.name]

    # Train SVD
    reader = Reader(line_format='user item rating timestamp', sep='\t', rating_scale=(1, 5))
    dataset = Dataset.load_from_file(data_filepath, reader=reader)
    trainset = dataset.build_full_trainset()

    algorithm = SVD(n_factors=5, n_epochs=200, biased=False)
    algorithm.fit(trainset)
    rating = algorithm.predict(str(user_id), str(movie_id))

    # Show results
    if rating.details['was_impossible']:
        await ctx.send("Model could not produce a rating.")
        return
    await ctx.send("predicted rating is {0:.1f}".format(rating.est))


@bot.command(name='summary')
async def summary(ctx):
    """
    Provides a summary that includes the movies and their respective user rating.

    :param ctx:
    :return:
    """
    if ctx.author.name not in username_mapping:
        await ctx.send("Use !add_user to register yourself before viewing summaries.")
        return

    user_id = username_mapping[ctx.author.name]

    # Load the ratings file
    ratings_df = pd.read_csv(data_filepath, sep='\t', names=['user_id', 'movie_id', 'rating', 'timestamp'])

    # Filter ratings for the user
    user_ratings = ratings_df[ratings_df['user_id'] == user_id]

    if user_ratings.empty:
        await ctx.send("You haven't rated any movies yet!")
        return

    # Map movie IDs to titles
    user_ratings['title'] = user_ratings['movie_id'].map({v: k for k, v in movie_titles.items()})
    summary_ratings = user_ratings[['title', 'rating']]

    # Convert to formatted string
    formatted_ratings = "\n".join(f"{row['title']}: {row['rating']}" for _, row in summary_ratings.iterrows())

    # Limit to 2000 characters
    if len(formatted_ratings) > 2000:
        formatted_ratings = formatted_ratings[:1990] + "..."  # Truncate and add ellipsis

    # Send the summary to the user
    await ctx.send(f"```{formatted_ratings}```")


# ------------------ AI Integration ------------------
@bot.command(name='synopsis')
async def synopsis(ctx, *, movie_title: str):
    """
    Uses the OpenAI API to provide the synopsis of a movie.

    :param ctx:
    :param movie_title:
    :return:
    """
    # Prompt for OpenAI
    prompt = f"Please summarize the movie '{movie_title}' in a few sentences."

    response = client.chat.completions.create(
        model="gpt-3.5-turbo-0125",
        messages= [system_prompt, {"role": "user", "content": prompt}],
        temperature=0.5,
        timeout=30,
        max_tokens=400  # max 400 tokens or about 1600 characters
    )

    # AI's response
    synopsis_response = response.choices[0].message.content.strip()

    # Display results
    await ctx.send(f"Synopsis for '{movie_title}':\n{synopsis_response}")


@bot.command(name='airec')
async def airec(ctx):
    """
    Recommends 5 movies based on the user's past movie ratings.

    :param ctx:
    :return:
    """
    # Check whether the user is registered.
    if ctx.author.name not in username_mapping:
        await ctx.send("Use !add_user to register yourself before getting recommendations.")
        return

    # Set username in variable.
    user_id = username_mapping[ctx.author.name]

    # Load ratings file.
    ratings_df = pd.read_csv(data_filepath, sep='\t', names=['user_id', 'movie_id', 'rating', 'timestamp'])

    # Filter for the user within the ratings file.
    user_ratings = ratings_df[ratings_df['user_id'] == user_id]

    if user_ratings.empty:
        await ctx.send("You haven't rated any movies yet! Therefore, I can't provide recommendations.")
        return

    # Convert the dataframe of ratings to a 2D list for easy processing
    table_2d_list = user_ratings.values.tolist()

    # Remove the first and last item from each sublist
    modified_list_movies_ratings = [row[1:-1] for row in table_2d_list]

    # Collect the titles of the movies the user has rated
    rated_movie_titles = user_ratings['movie_id'].map({v: k for k, v in movie_titles.items()})
    movie_names_list = rated_movie_titles.tolist()

    for i in range(len(modified_list_movies_ratings)):
        modified_list_movies_ratings[i][0] = movie_names_list[i]

    print(modified_list_movies_ratings)

    # Use AI to make predictions
    prompt = f"""
    Analyze the following 2D list of movie ratings called 'userData': {modified_list_movies_ratings}.
    The format of the userData is [[movieName, movieRating], ...], where each movieRating is between 1 and 5, with 1 being the least enjoyable and 5 being the most enjoyable. Based on this list, recommend 5 movies apart from the ones in the given userData that the user might enjoy:
    
    Alter the movieName prior to analysis of userData as below if there are commas in the movieData string:
    E.g. ['Shawshank Redemption, The (1994)', 5] ----> ['The Shawshank Redemption (1994)', 5]
    
    1. Do NOT recommend movies that are similar to those rated 1 or 2.
    2. Do NOT recommend movies already in the userData.
    3. Only give the 5 recommendations and nothing else.
    """

    response = client.chat.completions.create(
        model="gpt-3.5-turbo-0125",
        messages=[system_prompt, {"role": "user", "content": prompt}],
        temperature=0.5,
        timeout=30,
        max_tokens=400  # max 400 tokens or about 1600 characters
    )

    recommendation = response.choices[0].message.content.strip()
    recommended = recommendation.split("\n")

    # Display AI's response
    await ctx.send("AI Movie Recommendations:\n" + "\n".join(recommended))

# Run using token
bot.run(os.getenv("TOKEN"))

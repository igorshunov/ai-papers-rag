import re

import snowballstemmer

RU = snowballstemmer.stemmer("russian")
EN = snowballstemmer.stemmer("english")
STOP = set(
    "и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее "
    "мне было вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть "
    "был него до вас нибудь опять уж вам ведь там потом себя ничего ей может они тут где есть "
    "надо ней для мы тебя их чем была сам чтоб без будто чего раз тоже себе под будет ж тогда "
    "кто этот того потому этого какой совсем ним здесь этом один почти мой тем чтобы the a an "
    "and or to of in is are for on with as by".split()
)


def tokens(text):
    words = re.findall(r"[a-zа-яё0-9]+", text.lower())
    return [
        RU.stemWord(w) if re.search("[а-яё]", w) else EN.stemWord(w) for w in words if w not in STOP
    ]

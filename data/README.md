`words_ru.txt` — 1.34 млн русских словоформ (словарь Зализняка в сборке
danakt/russian-words, cp1251 -> utf-8), отфильтровано `[а-яё]{3,14}`.
Нужен только генератору синтетики. В git не кладётся (27 МБ):

  curl -sL -o ru.txt https://raw.githubusercontent.com/danakt/russian-words/master/russian.txt
  iconv -f cp1251 -t utf-8 ru.txt | grep -E '^[а-яё]{3,14}$' | sort -u > data/words_ru.txt

`real/` — 37 капч из Telegram-экспорта с ответами, которые вводил человек.
В обучение не попадают, только в оценку.

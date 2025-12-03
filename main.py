import os
from dotenv import load_dotenv

# Загружаем переменные окружения из файла .env (там лежит наш API ключ)
load_dotenv()

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Импортируем наш системный промпт и список задач
from prompt import prompt_system
from tasks import content

import logging

# Настраиваем логирование, чтобы записывать всё в файл chat_session.log
logging.basicConfig(
    filename="chat_session.log",
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    encoding="utf-8"
)

######################
# Настройки модели
model = "openai/gpt-4.1-mini"
temperature = 0.2

# Берём API-ключ из переменной окружения
api_key = os.getenv("OPENROUTER_API_KEY")

# Создаём объект модели (LLM), через который будем отправлять запрос
llm = ChatOpenAI(
            model=model,
            api_key=api_key,
            base_url="https://openrouter.ai/api/v1",
            temperature=temperature,
        )

# Создаём шаблон промпта: сначала системное сообщение, потом человеческое
prompt = ChatPromptTemplate.from_messages([
    ("system", prompt_system),
    ("human", "Проанализируй мои дела:\n\n{tasks}\n\n"),
])

# Логируем то, что отправим в модель (системный промпт и задачи)
logging.info("=== MODEL REQUEST ===")
logging.info("SYSTEM PROMPT:\n" + prompt_system)
logging.info("USER TASKS:\n" + content)

# Собираем цепочку: промпт → модель → парсер строки
chain = prompt | llm | StrOutputParser()

# Отправляем в модель подстановку всех задач
response = chain.invoke({"tasks": content})

# Печатаем красивый разделитель и сам ответ модели
print("\n" + "="*50)
print(response)
print("="*50)

# Логируем ответ модели, чтобы видеть, что она вернула
logging.info("=== MODEL RESPONSE ===")
logging.info(response)

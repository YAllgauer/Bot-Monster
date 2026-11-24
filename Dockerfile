FROM python:3.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependências primeiro: só são reinstaladas quando o requirements.txt muda
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY bot_monster_discord.py .
COPY modelo/monster.onnx modelo/monster.onnx

# Usuário sem privilégios; o banco fica em /dados (volume montado do servidor)
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin bot \
    && mkdir /dados && chown bot /dados
USER bot
ENV DB_PATH=/dados/monster.db

CMD ["python", "bot_monster_discord.py"]

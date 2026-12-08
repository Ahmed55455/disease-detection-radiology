# Online demo on Hugging Face Spaces (Docker).
# The Space needs only 3 files: this Dockerfile, README.md (from this folder) and the
# model checkpoint efficientnet_b0_8ep_best.pt. The code is downloaded from GitHub here,
# so after a new git push, press "Factory rebuild" in the Space settings.
FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        git nginx libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
WORKDIR /home/user/app

ARG REPO=https://github.com/Ahmed55455/disease-detection-radiology.git
ARG BRANCH=main
RUN git clone --depth 1 --branch ${BRANCH} ${REPO} .

RUN pip install --no-cache-dir torch==2.5.1 torchvision==0.20.1 \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

COPY efficientnet_b0_8ep_best.pt model/checkpoints/efficientnet_b0_8ep_best.pt
RUN chown -R user:user /home/user/app

USER user
ENV XRAY_AUTH=1 EXPLAIN_BACKEND=template PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["bash", "deploy/huggingface/start.sh"]

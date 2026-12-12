# syntax=docker/dockerfile:1.7-labs
FROM debian:bookworm-slim AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake pkg-config default-libmysqlclient-dev libcurl4-openssl-dev libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# init-db resolves schema.sql relative to this path in the compiled binary.
WORKDIR /app
COPY CMakeLists.txt .
COPY --exclude=**/ggml-medium.bin third_party/ third_party/
COPY include/ include/
COPY src/ src/
RUN cmake -S . -B /build -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DGGML_NATIVE=OFF \
    && cmake --build /build --target voice_risk_mvp --parallel 2

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl default-mysql-client ffmpeg libcurl4 libgomp1 libmariadb3 libssl3 python3 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
# Keep the weights in a separate layer so application updates can reuse it.
COPY --chmod=0444 third_party/whisper.cpp/ggml-medium.bin /models/ggml-medium.bin
# COPY can apply the file mode to a newly created parent directory, too.
RUN chmod 0555 /models
COPY --from=build /build/voice_risk_mvp /usr/local/bin/voice_risk_mvp
COPY deploy/mysql/schema.sql deploy/mysql/schema.sql
COPY resources/ resources/
COPY scripts/mvp_annotation_tool.py scripts/
COPY third_party/whisper.cpp/models/for-tests-silero-v5.1.2-ggml.bin third_party/whisper.cpp/models/
COPY third_party/whisper.cpp/LICENSE /usr/share/doc/voice-risk-mvp/whisper-LICENSE
COPY third_party/nlohmann/LICENSE.MIT /usr/share/doc/voice-risk-mvp/json-LICENSE

ENV WHISPER_MODEL_PATH=/models/ggml-medium.bin \
    VAD_MODEL_PATH=/app/third_party/whisper.cpp/models/for-tests-silero-v5.1.2-ggml.bin \
    WHISPER_USE_GPU=0 \
    HTTP_HOST=0.0.0.0 \
    HTTP_PORT=18090
USER 65532:65532
RUN test -r "$WHISPER_MODEL_PATH" && test -s "$WHISPER_MODEL_PATH" && test -r "$VAD_MODEL_PATH"
EXPOSE 18090
ENTRYPOINT ["voice_risk_mvp"]
CMD ["http"]

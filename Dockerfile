FROM node:22-alpine

LABEL io.modelcontextprotocol.server.name="io.github.rhinorescuejason-cpu/jepa-video-keyframe-mcp"
LABEL org.opencontainers.image.source="https://github.com/rhinorescuejason-cpu/jepa-video-keyframe-mcp"
LABEL org.opencontainers.image.description="Zero-dependency CPU JEPA latent surprise MCP Server & CLI for extracting high-signal video keyframes, suppressing background nuisance motion, exporting CMX 3600 EDL/YouTube chapters, and cutting VLM video tokens by 80-95%."
LABEL org.opencontainers.image.licenses="MIT"

RUN apk add --no-cache ffmpeg

WORKDIR /app
COPY package.json ./
COPY bin ./bin
COPY src ./src

ENTRYPOINT ["node", "/app/bin/jepa-video-keyframe-mcp.mjs", "--mcp"]

FROM cardioagent-ops-llm-server:latest

# Copy custom Modelfile and entrypoint script
COPY llm_finetuning/Modelfile /root/Modelfile
COPY docker/llm_server/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 11434
ENTRYPOINT ["/entrypoint.sh"]

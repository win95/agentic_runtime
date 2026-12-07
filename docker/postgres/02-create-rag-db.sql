-- RAG service database on the shared Postgres server (see docker-compose).
SELECT 'CREATE DATABASE rag_service'
WHERE NOT EXISTS (SELECT FROM pg_database WHERE datname = 'rag_service')\gexec
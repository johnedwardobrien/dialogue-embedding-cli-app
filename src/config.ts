import { config } from 'dotenv';

config();

export interface AppConfig {
  openai: {
    apiKey: string;
  };
  pinecone: {
    apiKey: string;
    indexName: string;
  };
  dimensions?: number; // Shared dimension for both OpenAI embeddings and Pinecone validation
}

export function loadConfig(): AppConfig {
  const openaiApiKey = process.env.OPENAI_API_KEY;
  const pineconeApiKey = process.env.PINECONE_API_KEY;
  const pineconeIndexName = process.env.PINECONE_INDEX_NAME;
  
  // Shared dimension for both OpenAI and Pinecone
  const dimensions = process.env.EMBEDDING_DIMENSIONS
    ? parseInt(process.env.EMBEDDING_DIMENSIONS)
    : undefined;

  // Validate required values - throw early if missing
  if (!openaiApiKey) {
    throw new Error('OPENAI_API_KEY is required but not set in environment variables');
  }
  if (!pineconeApiKey) {
    throw new Error('PINECONE_API_KEY is required but not set in environment variables');
  }
  if (!pineconeIndexName) {
    throw new Error('PINECONE_INDEX_NAME is required but not set in environment variables');
  }

  return {
    openai: {
      apiKey: openaiApiKey,
    },
    pinecone: {
      apiKey: pineconeApiKey,
      indexName: pineconeIndexName,
    },
    dimensions,
  };
}


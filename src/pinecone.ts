import { Pinecone } from '@pinecone-database/pinecone';
import type { EmbeddingResult } from './embeddings.js';

export interface PineconeConfig {
  apiKey: string;
  indexName: string;
}

export async function initializePinecone(config: PineconeConfig): Promise<Pinecone> {
  try {
    // Serverless Pinecone initialization
    let pinecone: Pinecone;
    try {
      pinecone = new Pinecone({
        apiKey: config.apiKey,
      });
    } catch (error) {
      throw new Error(
        `Failed to initialize Pinecone (serverless): ${error instanceof Error ? error.message : 'Unknown error'}\n` +
        `Check that your PINECONE_API_KEY is correct.`
      );
    }

    // Test connection by checking if index exists
    try {
      const index = pinecone.index(config.indexName);
      // Try to describe the index to verify it exists and is accessible
      await index.describeIndexStats();
    } catch (error) {
      const errorMessage = error instanceof Error ? error.message : 'Unknown error';
      
      // Provide specific error messages based on common issues
      if (errorMessage.includes('404') || errorMessage.includes('not found')) {
        throw new Error(
          `Pinecone index "${config.indexName}" not found.\n` +
          `Please verify:\n` +
          `  1. The index name "${config.indexName}" exists in your Pinecone account\n` +
          `  2. Your PINECONE_API_KEY has access to this index\n` +
          `  3. Check your Pinecone dashboard: https://app.pinecone.io/`
        );
      } else if (errorMessage.includes('401') || errorMessage.includes('unauthorized') || errorMessage.includes('authentication')) {
        throw new Error(
          `Pinecone authentication failed.\n` +
          `Please verify:\n` +
          `  1. Your PINECONE_API_KEY is correct\n` +
          `  2. The API key has not expired\n` +
          `  3. Get a new API key from: https://app.pinecone.io/`
        );
      } else if (errorMessage.includes('network') || errorMessage.includes('timeout') || errorMessage.includes('ECONNREFUSED')) {
        throw new Error(
          `Failed to connect to Pinecone (network error).\n` +
          `Please check:\n` +
          `  1. Your internet connection\n` +
          `  2. Pinecone service status: https://status.pinecone.io/\n` +
          `  3. Firewall/proxy settings\n` +
          `Original error: ${errorMessage}`
        );
      } else {
        throw new Error(
          `Failed to access Pinecone index "${config.indexName}": ${errorMessage}\n` +
          `Please verify your PINECONE_API_KEY and index name are correct.`
        );
      }
    }

    return pinecone;
  } catch (error) {
    // Re-throw with enhanced error message if it's already our custom error
    if (error instanceof Error && error.message.includes('Failed to')) {
      throw error;
    }
    // Otherwise wrap in a generic error
    throw new Error(
      `Pinecone initialization failed: ${error instanceof Error ? error.message : 'Unknown error'}\n` +
      `Please check your Pinecone configuration in your .env file.`
    );
  }
}

export async function storeEmbeddings(
  pinecone: Pinecone,
  indexName: string,
  embeddingResults: EmbeddingResult[],
  namespace?: string,
  expectedDimension?: number
): Promise<void> {
  // Validate dimension if provided
  if (expectedDimension && embeddingResults.length > 0) {
    const actualDimension = embeddingResults[0].embedding.length;
    if (actualDimension !== expectedDimension) {
      throw new Error(
        `Dimension mismatch: Embeddings have dimension ${actualDimension}, but expected ${expectedDimension}. ` +
        `Please recreate your Pinecone index with dimension ${actualDimension} or configure EMBEDDING_DIMENSIONS to ${actualDimension}.`
      );
    }
  }
  const index = pinecone.index(indexName);
  
  const vectors = embeddingResults.map((result, idx) => ({
    id: `${result.chunk.metadata.source}-chunk-${result.chunk.metadata.chunkIndex}`,
    values: result.embedding,
    metadata: {
      ...result.chunk.metadata,
      dialogue: result.chunk.extractedDialogue.substring(0, 500), // Store extracted dialogue (first 500 chars)
      originalText: result.chunk.text.substring(0, 300), // Store original text preview (first 300 chars)
    },
  }));

  // Upsert in batches of 100 (Pinecone limit)
  const batchSize = 100;
  for (let i = 0; i < vectors.length; i += batchSize) {
    const batch = vectors.slice(i, i + batchSize);
    await index.namespace(namespace || '').upsert(batch);
  }
}


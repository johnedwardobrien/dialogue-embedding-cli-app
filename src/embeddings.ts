import { OpenAIEmbeddings } from '@langchain/openai';
import type { Chunk } from './chunker.js';

export interface EmbeddingResult {
  chunk: Chunk;
  embedding: number[];
}

export async function generateEmbeddings(
  chunks: Chunk[],
  apiKey: string,
  batchSize: number = 500,
  dimensions?: number
): Promise<EmbeddingResult[]> {
  const embeddings = new OpenAIEmbeddings({
    openAIApiKey: apiKey,
    modelName: 'text-embedding-3-large',
    batchSize,
    ...(dimensions && { dimensions }),
  });

  const results: EmbeddingResult[] = [];
  
  for (let i = 0; i < chunks.length; i += batchSize) {
    const batch = chunks.slice(i, i + batchSize);
    const texts = batch.map(chunk => chunk.text);
    
    const embeddingVectors = await embeddings.embedDocuments(texts);
    
    for (let j = 0; j < batch.length; j++) {
      results.push({
        chunk: batch[j],
        embedding: embeddingVectors[j],
      });
    }
  }
  
  return results;
}


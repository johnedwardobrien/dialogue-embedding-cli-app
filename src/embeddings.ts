import { OpenAIEmbeddings } from '@langchain/openai';
import type { DialogueChunk } from './dialogueExtractor.js';

export interface EmbeddingResult {
  chunk: DialogueChunk;
  embedding: number[];
}

export async function generateEmbeddings(
  chunks: DialogueChunk[],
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
    // Use extracted dialogue only - chunks without dialogue should be filtered out before this
    const texts = batch.map(chunk => {
      if (!chunk.extractedDialogue || chunk.extractedDialogue.trim().length === 0) {
        throw new Error(`Chunk ${chunk.metadata.chunkIndex} has no extracted dialogue - should be filtered out before embedding generation`);
      }
      return chunk.extractedDialogue;
    });
    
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


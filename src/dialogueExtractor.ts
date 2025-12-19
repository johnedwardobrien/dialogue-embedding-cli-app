import { ChatOpenAI } from '@langchain/openai';
import type { Chunk } from './chunker.js';

export interface DialogueChunk extends Chunk {
  extractedDialogue: string;
}

export async function extractDialogue(
  chunks: Chunk[],
  apiKey: string,
  batchSize: number = 10
): Promise<DialogueChunk[]> {
  const model = new ChatOpenAI({
    modelName: 'gpt-4o',
    openAIApiKey: apiKey,
    temperature: 0,
  });

  const results: DialogueChunk[] = [];

  for (let i = 0; i < chunks.length; i += batchSize) {
    const batch = chunks.slice(i, i + batchSize);
    
    // Process each chunk in the batch
    const extractionPromises = batch.map(async (chunk) => {
      const prompt = `You are extracting dialogue spoken by Don Quixote (Don Quijote) from the following text passage. 

Extract ONLY the dialogue spoken by Don Quixote himself. Do not include:
- Narration
- Dialogue from other characters (Sancho Panza, etc.)
- Descriptions or actions
- Thoughts or inner monologue

If there is no dialogue by Don Quixote in this passage, return an empty string.

Text passage:
${chunk.text}

Return only the extracted dialogue, without quotation marks or attribution. If multiple dialogue segments exist, separate them with a single blank line.`;

      try {
        const response = await model.invoke(prompt);
        const extractedDialogue = typeof response.content === 'string' 
          ? response.content.trim() 
          : String(response.content).trim();

        return {
          ...chunk,
          extractedDialogue: extractedDialogue || '',
        };
      } catch (error) {
        // If extraction fails, use empty string for dialogue but keep the chunk
        console.error(`Error extracting dialogue from chunk ${chunk.metadata.chunkIndex}:`, error);
        return {
          ...chunk,
          extractedDialogue: '',
        };
      }
    });

    const extracted = await Promise.all(extractionPromises);
    results.push(...extracted);
  }

  return results;
}


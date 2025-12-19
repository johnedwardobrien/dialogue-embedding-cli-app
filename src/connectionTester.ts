import { OpenAIEmbeddings } from '@langchain/openai';
import { initializePinecone } from './pinecone.js';

export interface ConnectionTestResult {
  openai: { success: boolean; error?: string };
  pinecone: { success: boolean; error?: string };
}

export async function testConnections(
  openaiApiKey: string,
  pineconeApiKey: string,
  pineconeIndexName: string
): Promise<ConnectionTestResult> {
  const result: ConnectionTestResult = {
    openai: { success: false },
    pinecone: { success: false },
  };

  // Test OpenAI
  try {
    const embeddings = new OpenAIEmbeddings({
      openAIApiKey: openaiApiKey,
      modelName: 'text-embedding-3-large',
    });
    await embeddings.embedQuery('test');
    result.openai.success = true;
  } catch (error) {
    const errorMessage = error instanceof Error ? error.message : 'Unknown error';
    if (errorMessage.includes('401') || errorMessage.includes('unauthorized') || errorMessage.includes('Incorrect API key')) {
      result.openai.error = 'Invalid API key. Please check your OPENAI_API_KEY in .env file.';
    } else if (errorMessage.includes('429') || errorMessage.includes('rate limit')) {
      result.openai.error = 'Rate limit exceeded. Please try again later.';
    } else if (errorMessage.includes('network') || errorMessage.includes('timeout')) {
      result.openai.error = `Network error: ${errorMessage}`;
    } else {
      result.openai.error = errorMessage;
    }
  }

  // Test Pinecone
  try {
    const pinecone = await initializePinecone({
      apiKey: pineconeApiKey,
      indexName: pineconeIndexName,
    });
    const index = pinecone.index(pineconeIndexName);
    await index.describeIndexStats();
    result.pinecone.success = true;
  } catch (error) {
    const errorMessage = error instanceof Error ? error.message : 'Unknown error';
    if (errorMessage.includes('404') || errorMessage.includes('not found')) {
      result.pinecone.error = `Index "${pineconeIndexName}" not found. Please verify the index name in your Pinecone account.`;
    } else if (errorMessage.includes('401') || errorMessage.includes('unauthorized') || errorMessage.includes('authentication')) {
      result.pinecone.error = 'Invalid API key. Please check your PINECONE_API_KEY in .env file.';
    } else if (errorMessage.includes('network') || errorMessage.includes('timeout') || errorMessage.includes('ECONNREFUSED')) {
      result.pinecone.error = `Network error: ${errorMessage}`;
    } else {
      result.pinecone.error = errorMessage;
    }
  }

  return result;
}



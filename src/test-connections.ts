#!/usr/bin/env node

import { loadConfig } from './config.js';
import { initializePinecone } from './pinecone.js';
import { OpenAIEmbeddings } from '@langchain/openai';
import chalk from 'chalk';

async function testOpenAIConnection(apiKey: string): Promise<{ success: boolean; error?: string }> {
  try {
    const embeddings = new OpenAIEmbeddings({
      openAIApiKey: apiKey,
      modelName: 'text-embedding-3-large',
    });
    
    // Test with a small embedding request
    await embeddings.embedQuery('test');
    return { success: true };
  } catch (error) {
    const errorMessage = error instanceof Error ? error.message : 'Unknown error';
    
    if (errorMessage.includes('401') || errorMessage.includes('unauthorized') || errorMessage.includes('Incorrect API key')) {
      return { 
        success: false, 
        error: 'Invalid API key. Please check your OPENAI_API_KEY in .env file.' 
      };
    } else if (errorMessage.includes('429') || errorMessage.includes('rate limit')) {
      return { 
        success: false, 
        error: 'Rate limit exceeded. Please try again later.' 
      };
    } else if (errorMessage.includes('network') || errorMessage.includes('timeout')) {
      return { 
        success: false, 
        error: `Network error: ${errorMessage}` 
      };
    } else {
      return { 
        success: false, 
        error: errorMessage 
      };
    }
  }
}

async function testPineconeConnection(
  apiKey: string,
  indexName: string
): Promise<{ success: boolean; error?: string }> {
  try {
    const pinecone = await initializePinecone({
      apiKey,
      indexName,
    });
    
    // Test connection by checking index stats
    const index = pinecone.index(indexName);
    await index.describeIndexStats();
    
    return { success: true };
  } catch (error) {
    const errorMessage = error instanceof Error ? error.message : 'Unknown error';
    
    if (errorMessage.includes('404') || errorMessage.includes('not found')) {
      return { 
        success: false, 
        error: `Index "${indexName}" not found. Please verify the index name in your Pinecone account.` 
      };
    } else if (errorMessage.includes('401') || errorMessage.includes('unauthorized') || errorMessage.includes('authentication')) {
      return { 
        success: false, 
        error: 'Invalid API key. Please check your PINECONE_API_KEY in .env file.' 
      };
    } else if (errorMessage.includes('network') || errorMessage.includes('timeout') || errorMessage.includes('ECONNREFUSED')) {
      return { 
        success: false, 
        error: `Network error: ${errorMessage}` 
      };
    } else {
      return { 
        success: false, 
        error: errorMessage 
      };
    }
  }
}

async function testConnections() {
  console.log(chalk.cyan('\n🔍 Testing API Connections...\n'));
  
  let config;
  try {
    config = loadConfig();
  } catch (error) {
    console.log(chalk.red('✖ Configuration Error:'), error instanceof Error ? error.message : 'Unknown error');
    process.exit(1);
  }

  // Test OpenAI
  console.log(chalk.yellow('Testing OpenAI connection...'));
  if (!config.openai.apiKey) {
    console.log(chalk.red('✖ OpenAI: API key not configured'));
  } else {
    const openaiResult = await testOpenAIConnection(config.openai.apiKey);
    if (openaiResult.success) {
      console.log(chalk.green('✓ OpenAI: Connection successful'));
    } else {
      console.log(chalk.red('✖ OpenAI:'), openaiResult.error);
    }
  }

  // Test Pinecone
  console.log(chalk.yellow('\nTesting Pinecone connection...'));
  if (!config.pinecone.apiKey) {
    console.log(chalk.red('✖ Pinecone: API key not configured'));
  } else if (!config.pinecone.indexName) {
    console.log(chalk.red('✖ Pinecone: Index name not configured'));
  } else {
    const pineconeResult = await testPineconeConnection(
      config.pinecone.apiKey,
      config.pinecone.indexName
    );
    if (pineconeResult.success) {
      console.log(chalk.green('✓ Pinecone: Connection successful'));
      console.log(chalk.gray(`  Index: ${config.pinecone.indexName}`));
      console.log(chalk.gray('  Mode: Serverless'));
    } else {
      console.log(chalk.red('✖ Pinecone:'), pineconeResult.error);
    }
  }

  console.log(chalk.cyan('\n✨ Connection test complete\n'));
}

// Run if called directly
if (import.meta.url === `file://${process.argv[1]}`) {
  testConnections().catch((error) => {
    console.error(chalk.red('Error:'), error instanceof Error ? error.message : 'Unknown error');
    process.exit(1);
  });
}

export { testConnections };


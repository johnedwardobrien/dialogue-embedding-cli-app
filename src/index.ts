#!/usr/bin/env node

import { Command } from 'commander';
import ora from 'ora';
import chalk from 'chalk';
import { readTextFiles } from './fileReader.js';
import { chunkFiles } from './chunker.js';
import { extractDialogue } from './dialogueExtractor.js';
import { generateEmbeddings } from './embeddings.js';
import { initializePinecone, storeEmbeddings } from './pinecone.js';
import { loadConfig } from './config.js';
import { testConnections as testConnectionsCommand } from './test-connections.js';
import { testConnections as testConnectionApis } from './connectionTester.js';

const program = new Command();

program
  .name('genembeds')
  .description('CLI app to generate text embeddings from local files using OpenAI and store in Pinecone')
  .version('1.0.0')
  .allowExcessArguments(false);

// Test connections command
program
  .command('testConnections')
  .description('Test connections to OpenAI and Pinecone APIs')
  .action(async () => {
    try {
      await testConnectionsCommand();
    } catch (error) {
      console.error(chalk.red('Error:'), error instanceof Error ? error.message : 'Unknown error');
      process.exit(1);
    }
  });

// Main generate command
const generateCmd = program
  .command('generate')
  .alias('gen')
  .description('Generate embeddings from text files')
  .argument('<files...>', 'Text files to process')
  .option('-c, --chunk-size <number>', 'Chunk size for text splitting', '1000')
  .option('-o, --chunk-overlap <number>', 'Chunk overlap size', '200')
  .option('-b, --batch-size <number>', 'Batch size for embedding generation', '100')
  .option('-d, --dimensions <number>', 'Embedding dimensions (overrides OpenAI default)', undefined)
  .option('-n, --namespace <string>', 'Pinecone namespace (optional)')
  .action(async (files: string[], options) => {
    try {
      // Load configuration
      const spinner = ora('Loading configuration...').start();
      const config = loadConfig();
      
      // Validate API keys
      if (!config.openai.apiKey) {
        spinner.fail('OpenAI API key not configured. Please set OPENAI_API_KEY in .env file');
        process.exit(1);
      }
      
      if (!config.pinecone.apiKey) {
        spinner.fail('Pinecone API key not configured. Please set PINECONE_API_KEY in .env file');
        process.exit(1);
      }
      
      if (!config.pinecone.indexName) {
        spinner.fail('Pinecone index name not configured. Please set PINECONE_INDEX_NAME in .env file');
        process.exit(1);
      }
      
      spinner.succeed('Configuration loaded');

      // Test connections - fail early if any connection fails
      spinner.start('Testing API connections...');
      const connectionTest = await testConnectionApis(
        config.openai.apiKey,
        config.pinecone.apiKey,
        config.pinecone.indexName
      );
      
      if (!connectionTest.openai.success || !connectionTest.pinecone.success) {
        spinner.fail('Connection test failed');
        if (!connectionTest.openai.success) {
          console.error(chalk.red('✖ OpenAI:'), connectionTest.openai.error);
        }
        if (!connectionTest.pinecone.success) {
          console.error(chalk.red('✖ Pinecone:'), connectionTest.pinecone.error);
        }
        process.exit(1);
      }

      // Read files
      spinner.start('Reading text files...');
      const fileContents = await readTextFiles(files);
      spinner.succeed(`Read ${fileContents.length} file(s)`);

      // Chunk text
      spinner.start('Chunking text with LangChain...');
      const chunks = await chunkFiles(
        fileContents,
        parseInt(options.chunkSize),
        parseInt(options.chunkOverlap)
      );
      spinner.succeed(`Created ${chunks.length} chunk(s)`);

      // Extract Don Quixote's dialogue from chunks
      spinner.start('Extracting Don Quixote dialogue with GPT-4o...');
      const dialogueChunks = await extractDialogue(
        chunks,
        config.openai.apiKey,
        5 // Smaller batch size for GPT-4o dialogue extraction
      );
      const chunksWithDialogue = dialogueChunks.filter(chunk => chunk.extractedDialogue.trim().length > 0);
      spinner.succeed(`Extracted dialogue from ${chunksWithDialogue.length} of ${chunks.length} chunk(s)`);

      // Generate embeddings only for chunks with dialogue
      spinner.start('Generating embeddings with OpenAI...');
      const dimensions = options.dimensions 
        ? parseInt(options.dimensions) 
        : config.dimensions;
      const embeddingResults = await generateEmbeddings(
        chunksWithDialogue,
        config.openai.apiKey,
        parseInt(options.batchSize),
        dimensions
      );
      const actualDimension = embeddingResults[0]?.embedding.length || 0;
      spinner.succeed(`Generated ${embeddingResults.length} embedding(s) with dimension ${actualDimension}`);

      // Initialize Pinecone
      spinner.start('Connecting to Pinecone...');
      let pinecone;
      try {
        pinecone = await initializePinecone({
          apiKey: config.pinecone.apiKey,
          indexName: config.pinecone.indexName,
        });
        spinner.succeed('Connected to Pinecone');
      } catch (error) {
        spinner.fail('Failed to connect to Pinecone');
        throw error; // Re-throw to be caught by outer catch block
      }

      // Store embeddings
      spinner.start('Storing embeddings in Pinecone...');
      await storeEmbeddings(
        pinecone,
        config.pinecone.indexName,
        embeddingResults,
        options.namespace,
        config.dimensions
      );
      spinner.succeed(`Stored ${embeddingResults.length} embedding(s) in Pinecone`);

      // Summary
      console.log('\n' + chalk.green('✓ Success!'));
      console.log(chalk.cyan(`  Files processed: ${fileContents.length}`));
      console.log(chalk.cyan(`  Chunks created: ${chunks.length}`));
      console.log(chalk.cyan(`  Chunks with dialogue: ${chunksWithDialogue.length}`));
      console.log(chalk.cyan(`  Embeddings generated: ${embeddingResults.length}`));
      console.log(chalk.cyan(`  Embedding dimension: ${actualDimension}`));
      console.log(chalk.cyan(`  Index: ${config.pinecone.indexName}`));
      if (options.namespace) {
        console.log(chalk.cyan(`  Namespace: ${options.namespace}`));
      }
      if (config.dimensions && config.dimensions !== actualDimension) {
        console.log(chalk.yellow(`  ⚠ Warning: Configured dimension (${config.dimensions}) doesn't match actual embedding dimension (${actualDimension})`));
      }

    } catch (error) {
      const errorMessage = error instanceof Error ? error.message : 'Unknown error';
      ora().fail(chalk.red(`Error: ${errorMessage}`));
      console.error(error);
      process.exit(1);
    }
  });

// Auto-detect: if first argument is not a command, treat it as files for generate
const args = process.argv.slice(2);
if (args.length > 0 && !['generate', 'gen', 'testConnections', '--help', '-h', '--version', '-V'].includes(args[0])) {
  // Insert 'generate' command before file paths
  process.argv = [process.argv[0], process.argv[1], 'generate', ...args];
}

program.parse();


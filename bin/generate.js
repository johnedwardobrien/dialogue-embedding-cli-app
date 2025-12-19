#!/usr/bin/env node

// Set up arguments for generate command
process.argv = [process.argv[0], process.argv[1], 'generate', ...process.argv.slice(2)];

// Import and run the main script
import('../dist/index.js');


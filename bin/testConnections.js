#!/usr/bin/env node

// Set up arguments for testConnections command
process.argv = [process.argv[0], process.argv[1], 'testConnections', ...process.argv.slice(2)];

// Import and run the main script
import('../dist/index.js');


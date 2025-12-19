import { readFile } from 'fs/promises';
import { extname } from 'path';

export interface FileContent {
  path: string;
  content: string;
  extension: string;
}

export async function readTextFile(filePath: string): Promise<FileContent> {
  try {
    const content = await readFile(filePath, 'utf-8');
    const extension = extname(filePath).toLowerCase();
    
    return {
      path: filePath,
      content,
      extension,
    };
  } catch (error) {
    throw new Error(`Failed to read file ${filePath}: ${error instanceof Error ? error.message : 'Unknown error'}`);
  }
}

export async function readTextFiles(filePaths: string[]): Promise<FileContent[]> {
  const results = await Promise.all(
    filePaths.map(filePath => readTextFile(filePath))
  );
  
  return results;
}


import { RecursiveCharacterTextSplitter } from 'langchain/text_splitter';

export interface Chunk {
  text: string;
  metadata: {
    source: string;
    chunkIndex: number;
    totalChunks: number;
  };
}

export async function chunkText(
  content: string,
  sourcePath: string,
  chunkSize: number = 1000,
  chunkOverlap: number = 200
): Promise<Chunk[]> {
  const textSplitter = new RecursiveCharacterTextSplitter({
    chunkSize,
    chunkOverlap,
  });

  const chunks = await textSplitter.splitText(content);
  
  return chunks.map((text: string, index: number) => ({
    text,
    metadata: {
      source: sourcePath,
      chunkIndex: index,
      totalChunks: chunks.length,
    },
  }));
}

export async function chunkFiles(
  fileContents: Array<{ path: string; content: string }>,
  chunkSize: number = 1000,
  chunkOverlap: number = 200
): Promise<Chunk[]> {
  const allChunks: Chunk[] = [];
  
  for (const file of fileContents) {
    const chunks = await chunkText(file.content, file.path, chunkSize, chunkOverlap);
    allChunks.push(...chunks);
  }
  
  return allChunks;
}


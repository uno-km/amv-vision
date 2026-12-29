/**
 * Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 OR Commercial-License
 */
/**
 * Type declarations for amv-vision Node.js SDK
 */

export interface VLMDescribeOptions {
  prompt?: string;
  systemPrompt?: string;
  maxTokens?: number;
  temperature?: number;
  topP?: number;
  topK?: number;
  repeatPenalty?: number;
  seed?: number;
  quality?: 'optimal' | 'high' | 'fast' | 'original';
  maxDim?: number;
}

export interface InferenceMetrics {
  backend: string;
  modelId: string;
  decodeMs: number;
  tokensPerSecond?: number;
}

export interface VLMResult {
  text: string;
  finishReason: string;
  wordCount: number;
  metrics: InferenceMetrics;
  warnings: string[];
}

export interface VLMContext {
  describe(imagePath: string, options?: VLMDescribeOptions): Promise<VLMResult>;
  ask(imagePath: string, question: string, options?: VLMDescribeOptions): Promise<string>;
  close(): void;
}

export interface LoadOptions {
  modelId?: string;
  modelPath?: string;
  /** 'auto' is the CPU. */
  device?: 'auto' | 'cpu' | 'vulkan' | 'gpu' | 'vulkan-force';
  threads?: number | 'auto';
  runtimePath?: string;
  mmprojPath?: string;
  allowDownload?: boolean;
  cacheRoot?: string;
  contextLimit?: number;
  /** GPU layers, with device 'vulkan'. */
  ngl?: number;
}

export interface DiagnosticReport {
  schemaVersion: number;
  platform: {
    system: string;
    machine: string;
    isAndroid: boolean;
  };
  hardware: {
    cpuCores: number;
    totalRamMb: number | null;
    availableRamMb: number | null;
  };
  vulkan: {
    loaderDetected: boolean;
    driverDetected: boolean;
    status: string;
  };
  modelsCount: number;
}

export interface ModelInfo {
  modelId: string;
  tier: string;
  state: string;
  sizeMb: number;
  path: string;
}

export namespace vlm {
  export function load(options?: LoadOptions): Promise<VLMContext>;
}

export namespace cache {
  export function listInstalled(): ModelInfo[];
  export function install(modelId: string, onProgress?: (file: string, downloaded: number, total: number) => void): Promise<void>;
  export function remove(modelId: string): boolean;
}

export namespace doctor {
  export function run(probeVulkan?: boolean): DiagnosticReport;
}

export namespace cv {
  export function canny(grayPixels: Uint8Array, width: number, height: number, low?: number, high?: number): Uint8Array;
  export function sobel(grayPixels: Uint8Array, width: number, height: number): { gradX: Float32Array; gradY: Float32Array; magnitude: Float32Array };
}

export namespace detect {
  export interface BBox {
    x: number;
    y: number;
    width: number;
    height: number;
    score?: number;
  }
  export function nms(boxes: BBox[], iouThreshold?: number): BBox[];
}

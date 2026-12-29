/**
 * Copyright (c) 2026 Uno Kim / AMEVA Foundation. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0 OR Commercial-License
 */
/**
 * amv-vision: Native On-Device Computer Vision & VLM Multimodal Inference Framework.
 * Dual-Engine (Python & Node.js/TypeScript) Native Module for Android Termux & ARM64.
 * Open-Source under Apache License 2.0.
 */

'use strict';

const errors = require('./lib/errors');
const cache = require('./lib/cache');
const vlm = require('./lib/vlm');
const doctor = require('./lib/doctor');
const cv = require('./lib/cv');
const detect = require('./lib/detect');

const packageJson = require('./package.json');
const version = packageJson.version;
const cacheManager = new cache.ModelCacheManager();
cacheManager.ModelCacheManager = cache.ModelCacheManager;

// One assignment per name: Node finds the names for ESM `import { ... }` by reading these lines.
exports.version = version;
exports.__version__ = version;
exports.errors = errors;
exports.cache = cacheManager;
exports.ModelCacheManager = cache.ModelCacheManager;
exports.vlm = vlm;
exports.load = vlm.load;
exports.doctor = doctor.runDoctor;
exports.cv = cv;
exports.detect = detect;

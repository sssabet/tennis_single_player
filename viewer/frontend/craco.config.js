module.exports = {
  webpack: {
    configure: (webpackConfig) => {
      // Find the source-map-loader rule and exclude @mediapipe packages
      const rules = webpackConfig.module.rules;
      const sourceMapRule = rules.find(
        (rule) => rule.loader && rule.loader.includes('source-map-loader')
      );
      
      if (sourceMapRule) {
        // Exclude @mediapipe packages from source-map-loader processing
        // This prevents warnings about missing source maps
        sourceMapRule.exclude = [
          /@babel(?:\/|\\{1,2})runtime/,
          /@mediapipe/,
        ];
      }
      
      return webpackConfig;
    },
  },
};


function PredictionResult({ result }) {
  if (!result || !result.success) {
    return null
  }

  // Determine recommendation color
  const getRecommendationColor = (recommendation) => {
    if (recommendation === 'BET OVER') {
      return 'bg-green-100 dark:bg-green-900/30 border-green-400 dark:border-green-700 text-green-800 dark:text-green-200'
    } else if (recommendation === 'BET UNDER') {
      return 'bg-red-100 dark:bg-red-900/30 border-red-400 dark:border-red-700 text-red-800 dark:text-red-200'
    } else {
      return 'bg-gray-100 dark:bg-gray-800 border-gray-400 dark:border-gray-600 text-gray-800 dark:text-gray-200'
    }
  }

  return (
    <div className="mt-8 space-y-6">
      <div className="border-t border-gray-200 dark:border-gray-700 pt-6">
        <h2 className="text-2xl font-bold text-gray-900 dark:text-white mb-6">
          Prediction Results
        </h2>

        {/* Player Info */}
        <div className="mb-6 p-4 bg-gray-50 dark:bg-gray-700/50 rounded-lg">
          <h3 className="text-lg font-semibold text-gray-900 dark:text-white">
            {result.player_name}
          </h3>
          <p className="text-sm text-gray-600 dark:text-gray-400">
            Season: {result.season}-{String(result.season + 1).slice(-2)} | 
            Stat: {result.stat} | 
            Line: {result.line}
          </p>
        </div>

        {/* Key Metrics Grid */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mb-6">
          <div className="p-4 bg-blue-50 dark:bg-blue-900/20 rounded-lg border border-blue-200 dark:border-blue-800">
            <div className="text-sm text-blue-600 dark:text-blue-400 font-medium">Model Prediction</div>
            <div className="text-2xl font-bold text-blue-900 dark:text-blue-100">{result.prediction}</div>
          </div>

          <div className="p-4 bg-purple-50 dark:bg-purple-900/20 rounded-lg border border-purple-200 dark:border-purple-800">
            <div className="text-sm text-purple-600 dark:text-purple-400 font-medium">Edge</div>
            <div className={`text-2xl font-bold ${result.edge >= 0 ? 'text-green-600 dark:text-green-400' : 'text-red-600 dark:text-red-400'}`}>
              {result.edge > 0 ? '+' : ''}{result.edge} ({result.direction})
            </div>
          </div>

          <div className="p-4 bg-indigo-50 dark:bg-indigo-900/20 rounded-lg border border-indigo-200 dark:border-indigo-800">
            <div className="text-sm text-indigo-600 dark:text-indigo-400 font-medium">Win Probability</div>
            <div className="text-2xl font-bold text-indigo-900 dark:text-indigo-100">{result.win_probability}%</div>
          </div>

          <div className="p-4 bg-amber-50 dark:bg-amber-900/20 rounded-lg border border-amber-200 dark:border-amber-800">
            <div className="text-sm text-amber-600 dark:text-amber-400 font-medium">Expected Value</div>
            <div className={`text-2xl font-bold ${result.expected_value >= 0 ? 'text-green-600 dark:text-green-400' : 'text-red-600 dark:text-red-400'}`}>
              {result.expected_value >= 0 ? '+' : ''}{result.expected_value}%
            </div>
          </div>
        </div>

        {/* Kelly Stake */}
        <div className="mb-6 p-4 bg-teal-50 dark:bg-teal-900/20 rounded-lg border border-teal-200 dark:border-teal-800">
          <div className="text-sm text-teal-600 dark:text-teal-400 font-medium">Kelly Stake</div>
          <div className="text-xl font-bold text-teal-900 dark:text-teal-100">
            {(result.kelly_stake * 100).toFixed(1)}% of bankroll
          </div>
          <p className="text-xs text-teal-600 dark:text-teal-400 mt-1">
            Optimal bet sizing based on Kelly Criterion
          </p>
        </div>

        {/* Recommendation */}
        <div className={`p-6 rounded-lg border-2 ${getRecommendationColor(result.recommendation)}`}>
          <div className="text-sm font-medium mb-2">Recommendation</div>
          <div className="text-3xl font-bold">{result.recommendation}</div>
        </div>

        {/* Actual Season Average (if available) */}
        {result.actual_season_average !== null && (
          <div className="mt-4 p-4 bg-gray-50 dark:bg-gray-700/50 rounded-lg">
            <div className="text-sm text-gray-600 dark:text-gray-400 font-medium">Actual Season Average</div>
            <div className="text-xl font-semibold text-gray-900 dark:text-white">
              {result.actual_season_average}
            </div>
            <p className="text-xs text-gray-500 dark:text-gray-400 mt-1">
              Difference from prediction: {Math.abs(result.prediction - result.actual_season_average).toFixed(2)}
            </p>
          </div>
        )}
      </div>
    </div>
  )
}

export default PredictionResult


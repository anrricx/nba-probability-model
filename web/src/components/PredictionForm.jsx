import { useState } from 'react'

function PredictionForm({ onPredict, loading }) {
  const [formData, setFormData] = useState({
    player: '',
    stat: 'POINTS',
    line: '',
    season: new Date().getFullYear() - 1, // Default to last year
    odds: -110
  })

  // Generate season options (last 10 years)
  const currentYear = new Date().getFullYear()
  const seasons = []
  for (let i = 0; i < 10; i++) {
    seasons.push(currentYear - i)
  }

  const handleSubmit = (e) => {
    e.preventDefault()
    
    // Validate form
    if (!formData.player.trim()) {
      alert('Please enter a player name')
      return
    }
    
    if (!formData.line || parseFloat(formData.line) <= 0) {
      alert('Please enter a valid betting line')
      return
    }

    onPredict({
      player: formData.player.trim(),
      stat: formData.stat,
      line: parseFloat(formData.line),
      season: parseInt(formData.season),
      odds: parseInt(formData.odds)
    })
  }

  const handleChange = (e) => {
    const { name, value } = e.target
    setFormData(prev => ({
      ...prev,
      [name]: value
    }))
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-6">
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Player Name */}
        <div>
          <label htmlFor="player" className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
            Player Name
          </label>
          <input
            type="text"
            id="player"
            name="player"
            value={formData.player}
            onChange={handleChange}
            placeholder="e.g., LeBron James"
            className="w-full px-4 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent bg-white dark:bg-gray-700 text-gray-900 dark:text-white placeholder-gray-400 dark:placeholder-gray-500"
            required
          />
        </div>

        {/* Stat Selection */}
        <div>
          <label htmlFor="stat" className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
            Stat
          </label>
          <select
            id="stat"
            name="stat"
            value={formData.stat}
            onChange={handleChange}
            className="w-full px-4 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent bg-white dark:bg-gray-700 text-gray-900 dark:text-white"
          >
            <option value="POINTS">Points</option>
            <option value="REBOUNDS">Rebounds</option>
            <option value="ASSISTS">Assists</option>
          </select>
        </div>

        {/* Betting Line */}
        <div>
          <label htmlFor="line" className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
            Betting Line
          </label>
          <input
            type="number"
            id="line"
            name="line"
            value={formData.line}
            onChange={handleChange}
            placeholder="e.g., 25.5"
            step="0.5"
            min="0"
            className="w-full px-4 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent bg-white dark:bg-gray-700 text-gray-900 dark:text-white placeholder-gray-400 dark:placeholder-gray-500"
            required
          />
        </div>

        {/* Season */}
        <div>
          <label htmlFor="season" className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
            Season
          </label>
          <select
            id="season"
            name="season"
            value={formData.season}
            onChange={handleChange}
            className="w-full px-4 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent bg-white dark:bg-gray-700 text-gray-900 dark:text-white"
          >
            {seasons.map(year => (
              <option key={year} value={year}>{year}-{String(year + 1).slice(-2)}</option>
            ))}
          </select>
        </div>

        {/* Odds (Optional) */}
        <div className="md:col-span-2">
          <label htmlFor="odds" className="block text-sm font-medium text-gray-700 dark:text-gray-300 mb-2">
            American Odds (Optional)
          </label>
          <input
            type="number"
            id="odds"
            name="odds"
            value={formData.odds}
            onChange={handleChange}
            placeholder="-110"
            className="w-full px-4 py-2 border border-gray-300 dark:border-gray-600 rounded-lg focus:ring-2 focus:ring-blue-500 focus:border-transparent bg-white dark:bg-gray-700 text-gray-900 dark:text-white placeholder-gray-400 dark:placeholder-gray-500"
          />
          <p className="mt-1 text-xs text-gray-500 dark:text-gray-400">
            Default: -110 (typical prop bet odds)
          </p>
        </div>
      </div>

      {/* Submit Button */}
      <button
        type="submit"
        disabled={loading}
        className="w-full py-3 px-6 bg-blue-600 hover:bg-blue-700 disabled:bg-gray-400 disabled:cursor-not-allowed text-white font-semibold rounded-lg transition-colors duration-200 shadow-lg hover:shadow-xl"
      >
        {loading ? 'Predicting...' : 'Get Prediction'}
      </button>
    </form>
  )
}

export default PredictionForm


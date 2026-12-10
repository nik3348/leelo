export type Run = {
  name: string
  checkpoints: string[]
  metrics: Metric[]
}

export type Metric = {
  step: number
  policy_loss: number
  top1: number
  value_loss: number
}

export type Evaluation = {
  fen: string
  side_to_move: 'white' | 'black'
  win_probability_for_side_to_move: number
  win_probability_for_white: number
  evaluation_cp_for_side_to_move: number
  best_move: string | null
}

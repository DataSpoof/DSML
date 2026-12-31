//! Two-player games and Monte Carlo tree search with UCT (Kocsis & Szepesvári 2006).

use crate::nets::argmax;
use dsml_core::Rng;

/// A two-player, zero-sum, turn-based game with perfect information.
pub trait Game: Clone {
    /// Number of different moves, legal or not.
    fn n_actions(&self) -> usize;
    /// Moves that are legal now. Empty only when the game is over.
    fn legal(&self) -> Vec<usize>;
    /// Play a move for the player to move.
    fn play(&mut self, action: usize);
    /// `None` while the game runs. Afterwards the result for the player who would move next:
    /// 1 won, 0 drawn, −1 lost.
    fn result(&self) -> Option<f32>;
    /// Observation from the point of view of the player to move.
    fn observe(&self) -> Vec<f32>;
}

/// Tic-tac-toe.
#[derive(Clone, Debug, Default, PartialEq, Eq, dsml_derive::State)]
pub struct TicTacToe {
    /// 0 empty, 1 first player, 2 second player.
    pub board: Vec<u8>,
    moves: usize,
}

impl TicTacToe {
    pub fn new() -> Self {
        TicTacToe {
            board: vec![0; 9],
            moves: 0,
        }
    }
    fn lost(&self) -> bool {
        const LINES: [[usize; 3]; 8] = [
            [0, 1, 2],
            [3, 4, 5],
            [6, 7, 8],
            [0, 3, 6],
            [1, 4, 7],
            [2, 5, 8],
            [0, 4, 8],
            [2, 4, 6],
        ];
        // only the player who just moved can have completed a line
        let last = 2 - (self.moves % 2) as u8;
        LINES
            .iter()
            .any(|l| l.iter().all(|&i| self.board[i] == last))
    }
}

impl Game for TicTacToe {
    fn n_actions(&self) -> usize {
        9
    }
    fn legal(&self) -> Vec<usize> {
        if self.lost() {
            return vec![];
        }
        (0..9).filter(|&i| self.board[i] == 0).collect()
    }
    fn play(&mut self, action: usize) {
        self.board[action] = 1 + (self.moves % 2) as u8;
        self.moves += 1;
    }
    fn result(&self) -> Option<f32> {
        if self.lost() {
            Some(-1.0)
        } else {
            (self.moves == 9).then_some(0.0)
        }
    }
    fn observe(&self) -> Vec<f32> {
        let me = 1 + (self.moves % 2) as u8;
        let own = self.board.iter().map(|&c| f32::from(u8::from(c == me)));
        let other = self
            .board
            .iter()
            .map(|&c| f32::from(u8::from(c != 0 && c != me)));
        own.chain(other).collect()
    }
}

struct Node {
    /// (action, child index or `usize::MAX` before the first visit).
    children: Vec<(usize, usize)>,
    visits: f32,
    /// Sum of results for the player to move at the parent.
    value: f32,
}

/// Search from `game` with `simulations` random playouts and return how often each move was tried.
/// `c` weighs exploration; √2 is the usual choice.
pub fn uct_visits<G: Game>(game: &G, simulations: usize, c: f32, rng: &mut Rng) -> Vec<f32> {
    let node = |g: &G| Node {
        children: g.legal().into_iter().map(|a| (a, usize::MAX)).collect(),
        visits: 0.0,
        value: 0.0,
    };
    let mut nodes = vec![node(game)];
    for _ in 0..simulations {
        let mut g = game.clone();
        let mut path = vec![0];
        // selection, until a move that was never tried
        loop {
            let at = path[path.len() - 1];
            if nodes[at].children.is_empty() {
                break;
            }
            let fresh: Vec<usize> = (0..nodes[at].children.len())
                .filter(|&i| nodes[at].children[i].1 == usize::MAX)
                .collect();
            if !fresh.is_empty() {
                let i = fresh[rng.gen_range(fresh.len())];
                g.play(nodes[at].children[i].0);
                nodes.push(node(&g));
                let new = nodes.len() - 1;
                nodes[at].children[i].1 = new;
                path.push(new);
                break;
            }
            let log = nodes[at].visits.ln();
            let score: Vec<f32> = nodes[at]
                .children
                .iter()
                .map(|&(_, n)| {
                    nodes[n].value / nodes[n].visits + c * (log / nodes[n].visits).sqrt()
                })
                .collect();
            let (a, n) = nodes[at].children[argmax(&score)];
            g.play(a);
            path.push(n);
        }
        // random playout
        let mut flips = 0;
        while g.result().is_none() {
            let legal = g.legal();
            g.play(legal[rng.gen_range(legal.len())]);
            flips += 1;
        }
        // the result for the player to move at the last node, passed up with alternating signs
        let last = g.result().unwrap_or(0.0);
        let mut r = if flips % 2 == 0 { last } else { -last };
        for &n in path.iter().rev() {
            nodes[n].visits += 1.0;
            nodes[n].value -= r;
            r = -r;
        }
    }
    let mut out = vec![0.0; game.n_actions()];
    for &(a, n) in &nodes[0].children {
        out[a] = if n == usize::MAX {
            0.0
        } else {
            nodes[n].visits
        };
    }
    out
}

/// The move that UCT visits most.
pub fn uct_move<G: Game>(game: &G, simulations: usize, rng: &mut Rng) -> usize {
    argmax(&uct_visits(game, simulations, 2f32.sqrt(), rng))
}

/// Play one game between two move choosers. Returns the result for the first player.
pub fn play_game<G: Game>(
    mut game: G,
    mut first: impl FnMut(&G) -> usize,
    mut second: impl FnMut(&G) -> usize,
) -> f32 {
    let mut turn = 0;
    loop {
        if let Some(r) = game.result() {
            return if turn % 2 == 0 { r } else { -r };
        }
        let a = if turn % 2 == 0 {
            first(&game)
        } else {
            second(&game)
        };
        game.play(a);
        turn += 1;
    }
}

/// Choose a random legal move.
pub fn random_move<G: Game>(game: &G, rng: &mut Rng) -> usize {
    let legal = game.legal();
    legal[rng.gen_range(legal.len())]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uct_wins_blocks_and_never_loses() {
        let mut rng = Rng::new(0);
        // first player to move and win at 2: X X . / O O . / . . .
        let mut g = TicTacToe::new();
        [0, 3, 1, 4].iter().for_each(|&a| g.play(a));
        assert_eq!(uct_move(&g, 500, &mut rng), 2);
        // second player has to block at 2: X X . / O . . / . . .
        let mut g = TicTacToe::new();
        [0, 3, 1].iter().for_each(|&a| g.play(a));
        assert_eq!(uct_move(&g, 1000, &mut rng), 2);
        let mut wins = 0;
        for i in 0..30u64 {
            let (mut a, mut b) = (Rng::new(i), Rng::new(100 + i));
            let search = |g: &TicTacToe| uct_move(g, 2000, &mut a);
            let random = |g: &TicTacToe| random_move(g, &mut b);
            let r = if i % 2 == 0 {
                play_game(TicTacToe::new(), search, random)
            } else {
                -play_game(TicTacToe::new(), random, search)
            };
            assert!(r >= 0.0, "lost game {i}");
            wins += usize::from(r > 0.0);
        }
        assert!(wins >= 24, "{wins}");
    }
}

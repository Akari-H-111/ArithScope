import Tower
import Image

namespace Profile
open PrimeStep
noncomputable section
variable {I : Type}

def reduce (n : ℕ) (x : V I) : I → ZMod n := fun i => x i

theorem respect (n : ℕ) (W : V I ≃+ V I) (x y : V I)
    (h : reduce n x = reduce n y) : reduce n (W x) = reduce n (W y) := by
  have div (i : I) : (n : ℤ) ∣ y i - x i :=
    (ZMod.intCast_eq_intCast_iff_dvd_sub _ _ _).mp (congrFun h i)
  choose z hz using div
  have e : y - x = (n : ℤ) • z := by
    funext i
    simpa [Pi.smul_apply] using hz i
  have eq : W y - W x = (n : ℤ) • W z := by rw [← map_sub, e, map_zsmul]
  funext i
  apply (ZMod.intCast_eq_intCast_iff_dvd_sub _ _ _).mpr
  exact ⟨W z i, by simpa [Pi.smul_apply] using congrFun eq i⟩

theorem diagonal_image (n : ℕ) (T : V I → V I) (d : V I) (hd : Diagonal T d)
    (g : I → ZMod n) (hg : ∀ i, (d i : ZMod n) = g i) :
    Nonempty (Set.range (reduce n ∘ T) ≃
      Set.range (fun x : I → ZMod n => fun i => g i * x i)) := by
  obtain ⟨U,W,h⟩ := hd
  let lift := fun x : I → ZMod n => (fun i => (x i).cast : V I)
  have section_eq (x : I → ZMod n) : reduce n (lift x) = x :=
    funext fun i => ZMod.intCast_zmod_cast (x i)
  let map := fun x => reduce n (W (lift x))
  have ok (x : V I) : map (reduce n x) = reduce n (W x) :=
    respect n W _ _ (section_eq _)
  have inj : Function.Injective map := by
    intro x y e
    have eq := respect n W.symm (W (lift x)) (W (lift y)) e
    rwa [W.symm_apply_apply, W.symm_apply_apply, section_eq, section_eq] at eq
  let f := fun x : I → ZMod n => fun i => g i * x i
  have factor : map ∘ (reduce n ∘ T) = f ∘ (reduce n ∘ U) := by
    funext x i
    simp only [Function.comp_apply, ok]
    change (↑(W (T x) i) : ZMod n) = g i * ↑(U x i)
    rw [h, Int.cast_mul, hg]
  have onto : Function.Surjective (reduce n ∘ U) := by
    intro x
    exact ⟨U.symm (lift x), by rw [Function.comp_apply,U.apply_symm_apply,section_eq]⟩
  have eq := Equiv.Set.image map (Set.range (reduce n ∘ T)) inj
  rw [← Set.range_comp, factor, onto.range_comp] at eq
  exact ⟨eq⟩

theorem power (m : ℕ) (on : ℕ → Bool) (n : ℕ) (i : Sites m n) :
    weights m on n i = 0 ∨ ∃ v : ℕ, weights m on n i = radix m ^ v := by
  induction n with
  | zero =>
    cases h : on 0
    · left; simp [weights,h]
    · right; exact ⟨0, by simp [weights,h]⟩
  | succ n ih =>
    change Sites m n × D (Fin m) at i
    rcases i with ⟨i,_|(_|j)⟩
    · exact ih i
    · simp only [weights,pivots,level]
      split_ifs <;> first | (left; solve | simp) | right; exact ⟨n,rfl⟩ | right; exact ⟨n+1,(pow_succ _ _).symm⟩
    · simp only [weights,pivots,level]
      split_ifs <;> first | (left; solve | simp) | right; exact ⟨n+1,(pow_succ _ _).symm⟩

theorem tower_image (m : ℕ) (on : ℕ → Bool) (n s : ℕ) :
    ∃ v : Sites m n → ℕ,
      (∀ i, (weights m on n i = 0 ∧ v i = s) ∨ weights m on n i = radix m ^ v i) ∧
      Nonempty (Set.range (reduce ((m+2)^s) ∘ transform m on n) ≃
        Set.range (Mixed.block (fun i => mult ((m+2)^(v i)) ((m+2)^s)))) := by
  have ex (i : Sites m n) : ∃ v : ℕ, (weights m on n i = 0 ∧ v = s) ∨
      weights m on n i = radix m ^ v := by
    rcases power m on n i with h | ⟨v,h⟩
    · exact ⟨s, Or.inl ⟨h,rfl⟩⟩
    · exact ⟨v, Or.inr h⟩
  choose v hv using ex
  refine ⟨v,hv,diagonal_image _ _ _ (tower_diagonal m on n)
    (fun i => ↑((m+2)^(v i) : ℕ)) ?_⟩
  intro i
  rcases hv i with ⟨h,e⟩ | h
  · rw [h,e,Int.cast_zero,ZMod.natCast_self]
  · rw [h]
    simp [radix]

theorem tower_count (m : ℕ) (on : ℕ → Bool) (n s : ℕ)
    [Fintype (Sites m n)] [NeZero ((m+2)^s)]
    [Fintype (Set.range (reduce ((m+2)^s) ∘ transform m on n))] :
    ∃ v : Sites m n → ℕ,
      (∀ i, (weights m on n i = 0 ∧ v i = s) ∨ weights m on n i = radix m ^ v i) ∧
      Fintype.card (Set.range (reduce ((m+2)^s) ∘ transform m on n)) =
        (m+2) ^ Mixed.logSize v s := by
  classical
  obtain ⟨v, hv, ⟨equiv⟩⟩ := tower_image m on n s
  refine ⟨v, hv, ?_⟩
  let : ∀ i, Fintype (Set.range (mult ((m+2)^(v i)) ((m+2)^s))) := fun _ => Fintype.ofFinite _
  let : Fintype (Set.range (Mixed.block (fun i => mult ((m+2)^(v i)) ((m+2)^s)))) :=
    Fintype.ofFinite _
  exact (Fintype.card_congr equiv).trans (diagonal v (m+2) s (by omega))

#print axioms tower_count
end
end Profile
